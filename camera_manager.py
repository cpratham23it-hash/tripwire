"""
Owns one background thread per active feed. Each thread:
  1. opens the video source (webcam / RTSP url / resolved YouTube url)
  2. reads frames in a loop
  3. runs YOLO+ByteTrack every N frames (config.DETECT_EVERY_N_FRAMES)
  4. feeds tracked detections into that feed's ActivityAnalyzer
  5. draws bounding boxes + timecode onto the frame
  6. writes any new alerts to Mongo, saves a snapshot, and pushes the
     alert over WebSocket in real time
  7. keeps the latest JPEG bytes ready for the Flask MJPEG route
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
        # Middle ground: bigger/clearer than the emergency-smoothness
        # cap, still well below full 1080p so CPU inference stays usable.
        "format": "best[height<=640][ext=mp4]/best[height<=640]/best",
        "quiet": True,
        "noplaylist": True,
        "extractor_args": {"youtube": {"player_client": ["android"]}},
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(youtube_link, download=False)
        return info["url"]


class FeedWorker:
    def __init__(self, feed):
        self.feed_id = feed["id"]
        self.feed = feed
        self.running = False
        self.thread = None
        self.latest_jpeg = None
        self.jpeg_lock = threading.Lock()

        # Own detector + analyzer per feed — never shared, so tracker
        # state and loiter/zone state never leak between cameras.
        self.detector = Detector()
        self.analyzer = ActivityAnalyzer(settings_provider=database.get_settings)

    def start(self):
        self.running = True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join(timeout=2)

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

    def _run(self):
        cap = self._open_capture()
        if cap is None or not cap.isOpened():
            print(f"[camera_manager] could not open feed {self.feed_id} ({self.feed['type']})")
            self.running = False
            return

        frame_count = 0
        last_detections = []

        while self.running:
            ok, frame = cap.read()
            if not ok:
                time.sleep(0.5)
                continue

            # Downscale before doing any work — the biggest single lever
            # for CPU speed. 640px wide is plenty for YOLO accuracy.
            h, w = frame.shape[:2]
            if w > config.MAX_FRAME_WIDTH:
                scale = config.MAX_FRAME_WIDTH / w
                frame = cv2.resize(frame, (config.MAX_FRAME_WIDTH, int(h * scale)))

            frame_count += 1
            settings = database.get_settings()
            conf_threshold = settings["confidence"] / 100.0
            feed_armed = settings["armed"] and self.feed.get("armed", True)

            if frame_count % config.DETECT_EVERY_N_FRAMES == 0 and feed_armed:
                last_detections = self.detector.track(frame, confidence_threshold=conf_threshold)
                self._process_detections(last_detections, frame)

            annotated = self._draw_overlay(frame, last_detections, feed_armed)
            self._encode_and_store(annotated)

        cap.release()

    def _process_detections(self, detections, frame):
        h, w = frame.shape[:2]
        zone_polygon = self.feed.get("zone_polygon") or []
        # zone_polygon is stored normalized (0-1); convert to pixel space
        # to match detection centroids for the point-in-polygon test.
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

    def _draw_overlay(self, frame, detections, armed):
        if armed:
            flagged_ids = self.analyzer.active_track_ids_with_alerts()
            for d in detections:
                x1, y1, x2, y2 = [int(v) for v in d["bbox"]]
                is_flagged = d["track_id"] in flagged_ids
                color = (32, 176, 255) if is_flagged else (232, 216, 79)  # BGR: amber if flagged, cyan otherwise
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


class CameraManager:
    """Keeps a FeedWorker alive per active feed. app.py talks to this,
    never touches FeedWorker directly."""

    def __init__(self):
        self.workers = {}

    def add_feed(self, feed):
        if feed["id"] in self.workers:
            return
        worker = FeedWorker(feed)
        worker.start()
        self.workers[feed["id"]] = worker

    def remove_feed(self, feed_id):
        worker = self.workers.pop(feed_id, None)
        if worker:
            worker.stop()

    def get_worker(self, feed_id):
        return self.workers.get(feed_id)

    def restart_all(self):
        for feed in database.get_all_feeds():
            self.add_feed(feed)


manager = CameraManager()