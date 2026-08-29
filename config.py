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

# --- Weapon model (separate fine-tuned model, see train_weapon_model.py) ---
# Runs alongside the main model above, not instead of it — the weapon
# dataset only knows Gun/Knife, so it can't replace person detection.
WEAPON_MODEL_PATH = "weapon_best.pt"   # copy weapon_training/run1/weights/best.pt here once trained
WEAPON_CLASSES = {0: "gun", 1: "knife"}  # verify against the dataset's data.yaml — order may differ
WEAPON_CONFIDENCE_THRESHOLD = 0.15

# --- Fighting heuristic (behavioral, no training needed) ---
FIGHT_PROXIMITY_PX = 140            # two people this close together...
FIGHT_SPEED_THRESHOLD = 200         # ...both moving faster than this (px/sec)...
FIGHT_SUSTAIN_SECONDS = 1.5         # ...for at least this long -> flag

# --- Fall heuristic (behavioral, no training needed) ---
# Uses bounding-box aspect ratio: a standing person's box is tall and
# narrow; a fallen person's box is short and wide. A fast flip between
# the two states, combined with real downward movement, is a fall.
FALL_TALL_RATIO = 1.3               # height/width above this = "standing"
FALL_WIDE_RATIO = 0.85              # height/width below this = "down"
FALL_WINDOW_SECONDS = 1.5           # must flip within this window
FALL_MIN_DROP_PX = 40               # centroid must actually move down this much

# --- Detection defaults (overridden live by /api/settings) ---
DEFAULT_CONFIDENCE_THRESHOLD = 0.5
DEFAULT_LOITER_SECONDS = 30
MAX_FRAME_WIDTH = 640               # middle ground: bigger than 480, still capped
# Note: detection now runs in its own thread (see camera_manager.py),
# paced naturally by however long YOLO inference takes — no frame-skip
# counter needed anymore, streaming is fully decoupled from detection.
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