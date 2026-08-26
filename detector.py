"""
Wraps YOLO inference + tracking. Uses ultralytics' built-in ByteTrack
(model.track) instead of hand-rolled centroid matching — gives stable
track IDs across frames, which every heuristic in heuristics.py depends
on. Each FeedWorker owns its own Detector instance so tracker state
never mixes between camera sources.
"""

import torch
from ultralytics import YOLO
import config


def pick_device():
    """Auto-detect the best available compute device.
    CUDA > Apple Silicon MPS > CPU."""
    if torch.cuda.is_available():
        return 0
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class Detector:
    def __init__(self, model_path=config.YOLO_MODEL_PATH):
        self.device = pick_device()
        print(f"[detector] loading {model_path} on device={self.device}")
        self.model = YOLO(model_path)

    def track(self, frame, confidence_threshold=config.DEFAULT_CONFIDENCE_THRESHOLD):
        """
        Runs YOLO + ByteTrack on a single frame.
        Returns a list of dicts: {track_id, cls_id, label, conf, bbox, centroid}
        Only returns classes listed in config.RELEVANT_CLASSES.
        Detections without an assigned track_id (can happen on the very
        first frame or a low-confidence blip) are skipped — a track ID
        is required for every heuristic downstream.
        """
        results = self.model.track(
            frame,
            conf=confidence_threshold,
            persist=True,
            tracker="bytetrack.yaml",
            device=self.device,
            verbose=False,
        )[0]

        detections = []
        if results.boxes is None or results.boxes.id is None:
            return detections

        for box, track_id in zip(results.boxes, results.boxes.id):
            cls_id = int(box.cls[0])
            if cls_id not in config.RELEVANT_CLASSES:
                continue
            x1, y1, x2, y2 = [float(v) for v in box.xyxy[0]]
            conf = float(box.conf[0])
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            detections.append({
                "track_id": int(track_id),
                "cls_id": cls_id,
                "label": config.RELEVANT_CLASSES[cls_id],
                "conf": conf,
                "bbox": (x1, y1, x2, y2),
                "centroid": (cx, cy),
            })
        return detections