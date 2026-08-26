"""
Turns raw tracked detections into "suspicious activity" events.
One ActivityAnalyzer instance per feed (state must not mix between
cameras). Each heuristic fires at most once per track until that track
disappears, so a single loitering person doesn't spam ten alerts.

Heuristics implemented:
  - loitering        person stays in frame past a time threshold
  - restricted_zone   person's centroid enters a defined polygon zone
  - crowd             too many people in frame at once
  - abandoned_object  bag/suitcase stationary with no person nearby
  - running           person's centroid moves faster than a speed threshold
"""

import time
import math
import config


def point_in_polygon(point, polygon):
    """Standard ray-casting point-in-polygon test.
    polygon: list of (x, y) tuples, normalized 0-1 or pixel coords —
    just be consistent with the point you pass in."""
    if not polygon or len(polygon) < 3:
        return False
    x, y = point
    n = len(polygon)
    inside = False
    p1x, p1y = polygon[0]
    for i in range(n + 1):
        p2x, p2y = polygon[i % n]
        if y > min(p1y, p2y) and y <= max(p1y, p2y) and x <= max(p1x, p2x):
            if p1y != p2y:
                xinters = (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
            if p1x == p2x or x <= xinters:
                inside = not inside
        p1x, p1y = p2x, p2y
    return inside


class ActivityAnalyzer:
    def __init__(self, settings_provider):
        """settings_provider: zero-arg callable returning the current
        settings dict (so live changes from /api/settings apply immediately)."""
        self.tracks = {}
        self.settings_provider = settings_provider
        self.crowd_alerted = False

    def update(self, detections, zone_polygon=None):
        """Call once per processed frame. Returns a list of event dicts:
        {type, track_id, label, conf} for anything newly flagged this frame."""
        now = time.time()
        settings = self.settings_provider()
        loiter_seconds = settings.get("loiter", config.DEFAULT_LOITER_SECONDS)

        events = []
        people = [d for d in detections if d["label"] == "person"]
        seen_ids = set()

        for d in detections:
            tid = d["track_id"]
            seen_ids.add(tid)
            track = self.tracks.get(tid)

            if track is None:
                track = {
                    "label": d["label"],
                    "first_seen": now,
                    "last_seen": now,
                    "last_centroid": d["centroid"],
                    "last_time": now,
                    "speed": 0.0,
                    "stationary_since": now,
                    "alerted_loiter": False,
                    "alerted_zone": False,
                    "alerted_running": False,
                    "alerted_abandoned": False,
                }
                self.tracks[tid] = track
            else:
                dt = max(now - track["last_time"], 1e-3)
                dist = math.hypot(
                    d["centroid"][0] - track["last_centroid"][0],
                    d["centroid"][1] - track["last_centroid"][1],
                )
                track["speed"] = dist / dt
                if track["speed"] > config.ABANDONED_MOVEMENT_EPSILON:
                    track["stationary_since"] = now
                track["last_centroid"] = d["centroid"]
                track["last_time"] = now

            track["last_seen"] = now

            if d["label"] == "person":
                if not track["alerted_loiter"] and (now - track["first_seen"]) >= loiter_seconds:
                    track["alerted_loiter"] = True
                    events.append({"type": "loitering", "track_id": tid, "label": d["label"], "conf": d["conf"]})

                if not track["alerted_running"] and track["speed"] > config.RUNNING_SPEED_THRESHOLD:
                    track["alerted_running"] = True
                    events.append({"type": "running", "track_id": tid, "label": d["label"], "conf": d["conf"]})

                if zone_polygon and not track["alerted_zone"] and point_in_polygon(d["centroid"], zone_polygon):
                    track["alerted_zone"] = True
                    events.append({"type": "restricted_zone", "track_id": tid, "label": d["label"], "conf": d["conf"]})
            else:
                is_stationary = (now - track["stationary_since"]) >= config.ABANDONED_SECONDS
                near_person = any(
                    math.hypot(d["centroid"][0] - p["centroid"][0], d["centroid"][1] - p["centroid"][1])
                    < config.ABANDONED_PROXIMITY_PX
                    for p in people
                )
                if is_stationary and not near_person and not track["alerted_abandoned"]:
                    track["alerted_abandoned"] = True
                    events.append({"type": "abandoned_object", "track_id": tid, "label": d["label"], "conf": d["conf"]})
                elif near_person:
                    track["alerted_abandoned"] = False  # owner came back — allow re-flagging later

        # Crowd is frame-level, not per-track. Debounced so it fires once
        # per crowd event rather than every frame while it's true.
        crowd_threshold = settings.get("crowd_threshold", config.DEFAULT_CROWD_THRESHOLD)
        if len(people) >= crowd_threshold:
            if not self.crowd_alerted:
                self.crowd_alerted = True
                events.append({
                    "type": "crowd", "track_id": None, "label": "person",
                    "conf": max((p["conf"] for p in people), default=0.5),
                })
        else:
            self.crowd_alerted = False

        stale = [tid for tid, t in self.tracks.items() if now - t["last_seen"] > config.TRACK_TIMEOUT_SECONDS]
        for tid in stale:
            del self.tracks[tid]

        return events

    def active_track_ids_with_alerts(self):
        """Track IDs currently flagged by any heuristic — used to color
        bounding boxes amber instead of cyan when drawing the overlay."""
        return {
            tid for tid, t in self.tracks.items()
            if t["alerted_loiter"] or t["alerted_zone"] or t["alerted_running"] or t["alerted_abandoned"]
        }