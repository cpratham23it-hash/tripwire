"""
Owns one background feed per active camera. Each feed now runs TWO
independent threads instead of one:

  1. Capture thread — reads frames as fast as the source provides them,
     draws whatever the most recent detection results are, encodes to
     JPEG, and keeps it ready for streaming. Never blocked by YOLO.

  2. Detection thread — grabs whatever the latest frame is, runs
     YOLO+ByteTrack on it (this is the slow part on CPU), updates the
     shared detection results, and runs the heuristics/alerting.

This split is what actually fixes stream stuttering: on a single
thread, a slow YOLO pass on frame N blocks frame N+1 from ever being
read, so the video visibly freezes during every detection cycle. With
two threads, the stream always shows the newest frame immediately;
detection just updates the boxes whenever it happens to finish,
slightly lagging behind but never freezing anything.
"""

import cv2
import time
import threading
import os
from datetime import datetime

import config
import database
import events
from detector import Detector
from heuristics import ActivityAnalyzer


def resolve_youtube_url(youtube_link):
    """yt-dlp turns a normal YouTube watch link into a direct stream URL
    that cv2.VideoCapture can open."""
    import yt_dlp
    ydl_opts = {
        "format": "best[height<=640][ext=mp4]/best[height<=640]/best",
        "quiet": True,
        "noplaylist": True,
        "extractor_args": {"youtube": {"player_client": ["android"]}},
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(youtube_link, download=False)
        return info["url"]


def weapon_model_available():
    """Cheap existence check — doesn't load the model, just tells you
    whether training has been done yet."""
    return os.path.exists(config.WEAPON_MODEL_PATH)


class FeedWorker:
    def __init__(self, feed):
        self.feed_id = feed["id"]
        self.feed = feed
        self.running = False

        self.capture_thread = None
        self.detect_thread = None

        # Shared between the two threads — always access behind the lock.
        self.latest_frame = None
        self.frame_lock = threading.Lock()
        self.latest_detections = []
        self.det_lock = threading.Lock()

        self.latest_jpeg = None
        self.jpeg_lock = threading.Lock()

        self.detector = Detector()
        self.weapon_detector = Detector(config.WEAPON_MODEL_PATH, class_map=config.WEAPON_CLASSES) if weapon_model_available() else None
        self.analyzer = ActivityAnalyzer(settings_provider=database.get_settings)

    def start(self):
        self.running = True
        self.capture_thread = threading.Thread(target=self._capture_loop, daemon=True)
        self.detect_thread = threading.Thread(target=self._detect_loop, daemon=True)
        self.capture_thread.start()
        self.detect_thread.start()

    def stop(self):
        self.running = False
        if self.capture_thread:
            self.capture_thread.join(timeout=2)
        if self.detect_thread:
            self.detect_thread.join(timeout=2)

    def _open_capture(self):
        feed_type = self.feed["type"]
        source = self.feed["source"]
        try:
            if feed_type == "webcam":
                return cv2.VideoCapture(0)
            elif feed_type == "rtsp":
                return cv2.VideoCapture(source)
            elif feed_type == "youtube":
                direct_url = resolve_youtube_url(source)
                return cv2.VideoCapture(direct_url)
        except Exception as e:
            print(f"[camera_manager] failed to open {feed_type} source: {e}")
        return None

    # ---------------- Capture thread: streaming, never blocked by YOLO ----------------

    def _capture_loop(self):
        cap = self._open_capture()
        if cap is None or not cap.isOpened():
            print(f"[camera_manager] could not open feed {self.feed_id} ({self.feed['type']})")
            self.running = False
            return

        while self.running:
            ok, frame = cap.read()
            if not ok:
                time.sleep(0.3)
                continue

            h, w = frame.shape[:2]
            if w > config.MAX_FRAME_WIDTH:
                scale = config.MAX_FRAME_WIDTH / w
                frame = cv2.resize(frame, (config.MAX_FRAME_WIDTH, int(h * scale)))

            with self.frame_lock:
                self.latest_frame = frame

            settings = database.get_settings()
            armed = settings["armed"] and self.feed.get("armed", True)

            with self.det_lock:
                detections = list(self.latest_detections)

            annotated = self._draw_overlay(frame.copy(), detections, armed)
            self._encode_and_store(annotated)

        cap.release()

    def _draw_overlay(self, frame, detections, armed):
        if armed:
            flagged_keys = self.analyzer.active_track_keys_with_alerts()
            for d in detections:
                x1, y1, x2, y2 = [int(v) for v in d["bbox"]]
                track_key = f"{d['label']}:{d['track_id']}"
                is_weapon = d["label"] in ("gun", "knife")
                is_flagged = track_key in flagged_keys
                if is_weapon:
                    color = (0, 0, 255)  # BGR red — weapons always stand out regardless of flagged state
                elif is_flagged:
                    color = (32, 176, 255)  # amber
                else:
                    color = (232, 216, 79)  # cyan
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                label = f"{d['label']} #{d['track_id']} {d['conf']*100:.0f}%"
                cv2.putText(frame, label, (x1, max(y1 - 8, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

            zone_polygon = self.feed.get("zone_polygon") or []
            if zone_polygon:
                h, w = frame.shape[:2]
                pts = [(int(px * w), int(py * h)) for px, py in zone_polygon]
                for i in range(len(pts)):
                    cv2.line(frame, pts[i], pts[(i + 1) % len(pts)], (60, 60, 255), 1, cv2.LINE_AA)

        timecode = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")
        cv2.putText(frame, timecode, (10, frame.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)
        cv2.putText(frame, self.feed["camId"], (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        if not armed:
            cv2.putText(frame, "PAUSED", (10, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (140, 140, 140), 1, cv2.LINE_AA)
        return frame

    def _encode_and_store(self, frame):
        ok, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, config.JPEG_QUALITY])
        if ok:
            with self.jpeg_lock:
                self.latest_jpeg = buffer.tobytes()

    def get_jpeg(self):
        with self.jpeg_lock:
            return self.latest_jpeg

    # ---------------- Detection thread: slow YOLO work, isolated ----------------

    def _detect_loop(self):
        while self.running:
            with self.frame_lock:
                frame = None if self.latest_frame is None else self.latest_frame.copy()

            if frame is None:
                time.sleep(0.1)
                continue

            try:
                settings = database.get_settings()
                conf_threshold = settings["confidence"] / 100.0
                feed_armed = settings["armed"] and self.feed.get("armed", True)

                if feed_armed:
                    detections = self.detector.track(frame, confidence_threshold=conf_threshold)
                    if self.weapon_detector:
                        weapon_detections = self.weapon_detector.track(
                            frame, confidence_threshold=config.WEAPON_CONFIDENCE_THRESHOLD
                        )
                        detections = detections + weapon_detections
                    with self.det_lock:
                        self.latest_detections = detections
                    self._process_detections(detections, frame)
                else:
                    with self.det_lock:
                        self.latest_detections = []
                    time.sleep(0.2)
            except Exception as e:
                # One bad frame should never permanently freeze detection —
                # log it and keep the loop alive instead of letting the
                # thread die silently (which is what caused "stuck boxes").
                print(f"[camera_manager] detection error on {self.feed_id}: {e}")
                time.sleep(0.3)

    def _process_detections(self, detections, frame):
        h, w = frame.shape[:2]
        zone_polygon = self.feed.get("zone_polygon") or []
        pixel_zone = [(px * w, py * h) for px, py in zone_polygon] if zone_polygon else None

        events_fired = self.analyzer.update(detections, zone_polygon=pixel_zone)

        if events_fired:
            snapshot_path = self._save_snapshot(frame)
            for evt in events_fired:
                alert = database.create_alert(
                    feed=self.feed,
                    alert_type=evt["type"],
                    confidence=evt["conf"],
                    snapshot_path=snapshot_path,
                )
                events.emit_alert(alert)
                print(f"[alert] {alert['source']}: {alert['desc']}")

            if self.feed.get("status") != "flagged":
                database.update_feed(self.feed_id, {"status": "flagged"})
                self.feed["status"] = "flagged"
                events.emit_feed_status(self.feed_id, "flagged")
        else:
            people_present = any(d["label"] == "person" for d in detections)
            if not people_present and self.feed.get("status") == "flagged":
                database.update_feed(self.feed_id, {"status": "normal"})
                self.feed["status"] = "normal"
                events.emit_feed_status(self.feed_id, "normal")

    def _save_snapshot(self, frame):
        os.makedirs(config.SNAPSHOT_DIR, exist_ok=True)
        filename = f"alert_{datetime.utcnow().strftime('%Y%m%d_%H%M%S_%f')}.jpg"
        path = os.path.join(config.SNAPSHOT_DIR, filename)
        cv2.imwrite(path, frame)
        return path


class BrowserFeedWorker:
    """For feeds where the BROWSER supplies frames (via getUserMedia)
    instead of the server opening local hardware. No capture thread —
    the server never touches a camera device for these; frames arrive
    one at a time via process_frame(), pushed from a Socket.IO handler
    whenever the judge's/viewer's own browser sends one. This is what
    lets someone on a completely different machine use their own
    webcam through a deployed/tunneled instance of this app."""

    def __init__(self, feed):
        self.feed_id = feed["id"]
        self.feed = feed
        self.detector = Detector()
        self.weapon_detector = Detector(config.WEAPON_MODEL_PATH, class_map=config.WEAPON_CLASSES) if weapon_model_available() else None
        self.analyzer = ActivityAnalyzer(settings_provider=database.get_settings)
        self.busy_lock = threading.Lock()

    def start(self):
        pass  # no threads to spin up — frames arrive on demand

    def stop(self):
        pass  # no hardware/stream owned by this worker to release

    def process_frame(self, frame):
        """Runs detection on one frame pushed from the browser. Returns
        a list of normalized (0-1) bounding boxes for the frontend to
        draw with <canvas>, and fires alerts exactly like every other
        feed type. Returns None if a previous frame is still being
        processed — the frontend just skips that frame rather than
        queuing up a backlog."""
        if not self.busy_lock.acquire(blocking=False):
            return None
        try:
            settings = database.get_settings()
            conf_threshold = settings["confidence"] / 100.0
            feed_armed = settings["armed"] and self.feed.get("armed", True)
            if not feed_armed:
                return []

            detections = self.detector.track(frame, confidence_threshold=conf_threshold)
            if self.weapon_detector:
                detections += self.weapon_detector.track(frame, confidence_threshold=config.WEAPON_CONFIDENCE_THRESHOLD)

            self._process_detections(detections, frame)

            h, w = frame.shape[:2]
            flagged_keys = self.analyzer.active_track_keys_with_alerts()
            output = []
            for d in detections:
                x1, y1, x2, y2 = d["bbox"]
                track_key = f"{d['label']}:{d['track_id']}"
                output.append({
                    "label": d["label"],
                    "track_id": d["track_id"],
                    "conf": d["conf"],
                    "flagged": track_key in flagged_keys,
                    "is_weapon": d["label"] in ("gun", "knife"),
                    "bbox": [x1 / w, y1 / h, x2 / w, y2 / h],  # normalized so any display size works
                })
            return output
        finally:
            self.busy_lock.release()

    def _process_detections(self, detections, frame):
        zone_polygon = self.feed.get("zone_polygon") or []
        h, w = frame.shape[:2]
        pixel_zone = [(px * w, py * h) for px, py in zone_polygon] if zone_polygon else None
        events_fired = self.analyzer.update(detections, zone_polygon=pixel_zone)
        if events_fired:
            snapshot_path = self._save_snapshot(frame)
            for evt in events_fired:
                alert = database.create_alert(feed=self.feed, alert_type=evt["type"], confidence=evt["conf"], snapshot_path=snapshot_path)
                events.emit_alert(alert)
                print(f"[alert] {alert['source']}: {alert['desc']}")
            if self.feed.get("status") != "flagged":
                database.update_feed(self.feed_id, {"status": "flagged"})
                self.feed["status"] = "flagged"
                events.emit_feed_status(self.feed_id, "flagged")
        else:
            people_present = any(d["label"] == "person" for d in detections)
            if not people_present and self.feed.get("status") == "flagged":
                database.update_feed(self.feed_id, {"status": "normal"})
                self.feed["status"] = "normal"
                events.emit_feed_status(self.feed_id, "normal")

    def _save_snapshot(self, frame):
        os.makedirs(config.SNAPSHOT_DIR, exist_ok=True)
        filename = f"alert_{datetime.utcnow().strftime('%Y%m%d_%H%M%S_%f')}.jpg"
        path = os.path.join(config.SNAPSHOT_DIR, filename)
        cv2.imwrite(path, frame)
        return path


class CameraManager:
    """Keeps a FeedWorker alive per active feed. app.py talks to this,
    never touches FeedWorker directly."""

    def __init__(self):
        self.workers = {}

    def add_feed(self, feed):
        if feed["id"] in self.workers:
            return
        if feed["type"] == "browser":
            worker = BrowserFeedWorker(feed)
        else:
            worker = FeedWorker(feed)
        worker.start()
        self.workers[feed["id"]] = worker

    def remove_feed(self, feed_id):
        """Fully stops a feed's worker and releases its camera/stream
        hardware. Does NOT touch the database — callers decide whether
        this is a permanent delete or a temporary pause."""
        worker = self.workers.pop(feed_id, None)
        if worker:
            worker.stop()

    def resume_feed(self, feed_id):
        """Restarts a feed's worker (reopens the camera/stream) using
        whatever's currently saved in the database for it. No-op if
        it's already running."""
        if feed_id in self.workers:
            return
        feed = database.get_feed(feed_id)
        if feed:
            self.add_feed(feed)

    def get_worker(self, feed_id):
        return self.workers.get(feed_id)

    def restart_all(self):
        for feed in database.get_all_feeds():
            self.add_feed(feed)


manager = CameraManager()