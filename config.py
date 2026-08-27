"""
Central configuration. Keep every tunable value here so nothing is
hardcoded deep inside the detection/camera code.
"""

# --- MongoDB ---
MONGO_URI = "mongodb://localhost:27017/"
DB_NAME = "tripwire_db"

# --- YOLO ---
YOLO_MODEL_PATH = "yolov8n.pt"

RELEVANT_CLASSES = {
    0: "person",
    24: "backpack",
    26: "handbag",
    28: "suitcase",
}

# --- Detection defaults (overridden live by /api/settings) ---
DEFAULT_CONFIDENCE_THRESHOLD = 0.5
DEFAULT_LOITER_SECONDS = 30
DETECT_EVERY_N_FRAMES = 8          # smoothness over accuracy — detect less often
MAX_FRAME_WIDTH = 640               # middle ground: bigger than 480, still capped
TRACK_TIMEOUT_SECONDS = 5          # forget a track if unseen for this long

# --- Heuristic thresholds ---
DEFAULT_CROWD_THRESHOLD = 4        # people in frame at once -> crowd alert
RUNNING_SPEED_THRESHOLD = 260      # px/sec centroid movement -> running alert
ABANDONED_MOVEMENT_EPSILON = 6     # px/sec below this counts as "stationary"
ABANDONED_PROXIMITY_PX = 160       # object counts as "with someone" inside this radius
ABANDONED_SECONDS = 15             # stationary + unattended this long -> alert

# --- Streaming ---
JPEG_QUALITY = 75

# --- Snapshots ---
SNAPSHOT_DIR = "static/snapshots"