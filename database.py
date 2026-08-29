"""
One place for all MongoDB access. Every route/module imports from here
instead of touching pymongo directly, so the schema stays consistent.
"""

from datetime import datetime
from pymongo import MongoClient
from bson.objectid import ObjectId
import config

client = MongoClient(config.MONGO_URI)
db = client[config.DB_NAME]

feeds_col = db["feeds"]
alerts_col = db["alerts"]
settings_col = db["settings"]

DEFAULT_SETTINGS = {
    "armed": True,
    "model": "pretrained",
    "sensitivity": "medium",
    "confidence": 75,
    "loiter": 30,
    "browserAlerts": True,
    "emailAlerts": False,
    "email": "",
    "zones": ["entrance", "loading_dock", "restricted_zone_1"],
}


def serialize(doc):
    """Turn Mongo's ObjectId into a plain string id, and any datetime
    fields into ISO strings. This matters for more than REST responses —
    Flask's jsonify() tolerates raw datetimes, but python-socketio's
    emit() does NOT, and was silently killing the detection thread every
    time an alert fired. Converting here fixes both paths at once."""
    if doc is None:
        return None
    doc = dict(doc)
    doc["id"] = str(doc.pop("_id"))
    for key, value in doc.items():
        if isinstance(value, datetime):
            doc[key] = value.isoformat()
    return doc


def serialize_many(docs):
    return [serialize(d) for d in docs]


# ---------- Feeds ----------

def create_feed(name, feed_type, source, zone, zone_polygon=None):
    existing = feeds_col.count_documents({})
    cam_id = f"CAM-{existing + 1:02d}"
    doc = {
        "camId": cam_id,
        "name": name,
        "type": feed_type,       # "webcam" | "rtsp" | "youtube"
        "source": source,
        "zone": zone,
        # Normalized (0-1) polygon points, e.g. [[0.1,0.1],[0.4,0.1],[0.4,0.6],[0.1,0.6]]
        # Empty = no restricted-zone check for this feed.
        "zone_polygon": zone_polygon or [],
        "armed": True,
        "status": "normal",      # "normal" | "flagged"
        "created_at": datetime.utcnow(),
    }
    result = feeds_col.insert_one(doc)
    doc["_id"] = result.inserted_id
    return serialize(doc)


def get_all_feeds():
    return serialize_many(feeds_col.find().sort("created_at", 1))


def get_feed(feed_id):
    return serialize(feeds_col.find_one({"_id": ObjectId(feed_id)}))


def update_feed(feed_id, updates):
    feeds_col.update_one({"_id": ObjectId(feed_id)}, {"$set": updates})
    return get_feed(feed_id)


def delete_feed(feed_id):
    feeds_col.delete_one({"_id": ObjectId(feed_id)})


# ---------- Alerts ----------

ALERT_DESCRIPTIONS = {
    "loitering": "Loitering detected",
    "restricted_zone": "Restricted zone entered",
    "crowd": "Crowd threshold exceeded",
    "abandoned_object": "Unattended object left",
    "running": "Fast movement detected",
    "fighting": "Possible physical altercation",
    "fall_detected": "Person fall detected",
    "weapon_detected": "Weapon detected",
}

ALERT_SEVERITY = {
    "loitering": "med",
    "restricted_zone": "high",
    "crowd": "med",
    "abandoned_object": "high",
    "running": "med",
    "fighting": "high",
    "fall_detected": "high",
    "weapon_detected": "high",
}


def create_alert(feed, alert_type, confidence, snapshot_path=None):
    now = datetime.utcnow()
    doc = {
        "feed_id": feed["id"],
        "source": feed["camId"],
        "zone": feed.get("zone", "none"),
        "type": alert_type,
        "desc": ALERT_DESCRIPTIONS.get(alert_type, alert_type.replace("_", " ").title()),
        "severity": ALERT_SEVERITY.get(alert_type, "med"),
        "conf": round(confidence * 100),
        "snapshot_path": snapshot_path,
        "timestamp": now,
        "time": now.strftime("%H:%M:%S"),
    }
    result = alerts_col.insert_one(doc)
    doc["_id"] = result.inserted_id
    return serialize(doc)


def get_alerts(severity_filter=None, limit=200):
    query = {}
    if severity_filter and severity_filter != "all":
        query["severity"] = severity_filter
    cursor = alerts_col.find(query).sort("timestamp", -1).limit(limit)
    return serialize_many(cursor)


def delete_alert(alert_id):
    alerts_col.delete_one({"_id": ObjectId(alert_id)})


def clear_alerts():
    alerts_col.delete_many({})


# ---------- Settings (single document) ----------

def get_settings():
    doc = settings_col.find_one({"_id": "singleton"})
    if doc is None:
        doc = dict(DEFAULT_SETTINGS)
        doc["_id"] = "singleton"
        settings_col.insert_one(doc)
    doc = dict(doc)
    doc.pop("_id", None)
    return doc


def update_settings(updates):
    settings_col.update_one({"_id": "singleton"}, {"$set": updates}, upsert=True)
    return get_settings()