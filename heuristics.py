"""
Turns raw tracked detections into "suspicious activity" events.
One ActivityAnalyzer instance per feed (state must not mix between
cameras). Each heuristic fires at most once per track until that track
disappears or resets, so a single event doesn't spam ten alerts.

Heuristics implemented:
  - loitering        person stays in frame past a time threshold
  - restricted_zone   person's centroid enters a defined polygon zone
  - crowd             too many people in frame at once
  - abandoned_object  bag/suitcase stationary with no person nearby
  - running           person's centroid moves faster than a speed threshold
  - fighting          two people close together, both moving erratically fast
  - fall_detected     a person's box flips from tall/standing to short/down
  - weapon_detected   gun or knife detected (from the separate weapon model)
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
        # Pairwise "these two people look like they might be fighting"
        # state, keyed by a sorted (id_a, id_b) tuple so it survives
        # frame-to-frame regardless of detection order.
        self.fight_candidates = {}

    def update(self, detections, zone_polygon=None):
        """Call once per processed frame. Returns a list of event dicts:
        {type, track_id, label, conf} for anything newly flagged this frame."""
        now = time.time()
        settings = self.settings_provider()
        loiter_seconds = settings.get("loiter", config.DEFAULT_LOITER_SECONDS)

        events = []
        people = [d for d in detections if d["label"] == "person"]
        weapons = [d for d in detections if d["label"] in ("gun", "knife")]
        seen_ids = set()

        for d in detections:
            tid = d["track_id"]
            # Track IDs from the weapon model and the main model can
            # collide (both start counting from small integers on
            # separate ByteTrack instances) — namespace by label so
            # they never overwrite each other's state.
            track_key = f"{d['label']}:{tid}"
            seen_ids.add(track_key)
            track = self.tracks.get(track_key)

            x1, y1, x2, y2 = d["bbox"]
            width = max(x2 - x1, 1)
            height = max(y2 - y1, 1)
            aspect_ratio = height / width

            if track is None:
                track = {
                    "label": d["label"],
                    "first_seen": now,
                    "last_seen": now,
                    "last_centroid": d["centroid"],
                    "last_time": now,
                    "speed": 0.0,
                    "stationary_since": now,
                    "aspect_ratio": aspect_ratio,
                    "was_standing_at": now if aspect_ratio >= config.FALL_TALL_RATIO else None,
                    "standing_centroid": d["centroid"],
                    "alerted_loiter": False,
                    "alerted_zone": False,
                    "alerted_running": False,
                    "alerted_abandoned": False,
                    "alerted_fall": False,
                    "alerted_weapon": False,
                }
                self.tracks[track_key] = track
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
                track["aspect_ratio"] = aspect_ratio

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

                # --- Fall detection: standing -> down within a short window ---
                if aspect_ratio >= config.FALL_TALL_RATIO:
                    track["was_standing_at"] = now
                    track["standing_centroid"] = d["centroid"]
                    track["alerted_fall"] = False  # back on their feet — allow re-detection later
                elif aspect_ratio <= config.FALL_WIDE_RATIO and track["was_standing_at"] is not None:
                    time_since_standing = now - track["was_standing_at"]
                    drop_distance = d["centroid"][1] - track["standing_centroid"][1]  # +y = downward
                    if (not track["alerted_fall"]
                            and time_since_standing <= config.FALL_WINDOW_SECONDS
                            and drop_distance >= config.FALL_MIN_DROP_PX):
                        track["alerted_fall"] = True
                        events.append({"type": "fall_detected", "track_id": tid, "label": d["label"], "conf": d["conf"]})

            elif d["label"] in ("gun", "knife"):
                # Weapons alert immediately — no time threshold, this
                # isn't a "wait and see" situation. Fires once per
                # track until the weapon leaves frame and reappears.
                if not track["alerted_weapon"]:
                    track["alerted_weapon"] = True
                    events.append({"type": "weapon_detected", "track_id": tid, "label": d["label"], "conf": d["conf"]})

            else:
                # abandoned_object heuristic (backpack/handbag/suitcase)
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
                    track["alerted_abandoned"] = False

        # --- Fighting: pairwise check across current people ---
        fight_events = self._check_fighting(people, now)
        events.extend(fight_events)

        # --- Crowd: frame-level, debounced so it fires once per crowd event ---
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

        stale = [k for k, t in self.tracks.items() if now - t["last_seen"] > config.TRACK_TIMEOUT_SECONDS]
        for k in stale:
            del self.tracks[k]

        return events

    def _check_fighting(self, people, now):
        """Two people are 'fighting' candidates if they're close together
        and both moving fast/erratically. Requires that state to persist
        for FIGHT_SUSTAIN_SECONDS before actually alerting, so two people
        briefly brushing past each other doesn't trigger it."""
        events = []
        current_pairs = set()

        for i in range(len(people)):
            for j in range(i + 1, len(people)):
                a, b = people[i], people[j]
                key_a = f"person:{a['track_id']}"
                key_b = f"person:{b['track_id']}"
                track_a = self.tracks.get(key_a)
                track_b = self.tracks.get(key_b)
                if track_a is None or track_b is None:
                    continue

                dist = math.hypot(a["centroid"][0] - b["centroid"][0], a["centroid"][1] - b["centroid"][1])
                both_fast = track_a["speed"] > config.FIGHT_SPEED_THRESHOLD and track_b["speed"] > config.FIGHT_SPEED_THRESHOLD

                if dist < config.FIGHT_PROXIMITY_PX and both_fast:
                    pair_key = tuple(sorted([a["track_id"], b["track_id"]]))
                    current_pairs.add(pair_key)
                    if pair_key not in self.fight_candidates:
                        self.fight_candidates[pair_key] = {"since": now, "alerted": False}
                    candidate = self.fight_candidates[pair_key]
                    if not candidate["alerted"] and (now - candidate["since"]) >= config.FIGHT_SUSTAIN_SECONDS:
                        candidate["alerted"] = True
                        events.append({
                            "type": "fighting", "track_id": None, "label": "person",
                            "conf": max(a["conf"], b["conf"]),
                        })

        # Reset any pair that's no longer close/fast, so fighting can
        # be detected again later rather than being permanently spent.
        for pair_key in list(self.fight_candidates.keys()):
            if pair_key not in current_pairs:
                del self.fight_candidates[pair_key]

        return events

    def active_track_keys_with_alerts(self):
        """Namespaced track keys (e.g. 'person:3') currently flagged by
        any heuristic — used to color bounding boxes amber instead of
        cyan. Returns full keys, not bare IDs, because person and
        weapon tracks can coincidentally share the same numeric ID from
        their separate ByteTrack instances."""
        return {
            key for key, t in self.tracks.items()
            if t["alerted_loiter"] or t["alerted_zone"] or t["alerted_running"]
            or t["alerted_abandoned"] or t["alerted_fall"] or t["alerted_weapon"]
        }