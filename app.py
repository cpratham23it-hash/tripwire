"""
Tripwire backend.

Run:
    mongod --dbpath /path/to/data/db        # in its own terminal
    pip install -r requirements.txt
    python app.py

API surface (matches the frontend's state shape 1:1):
    GET    /api/feeds
    POST   /api/feeds            { name, type, source, zone }
    PATCH  /api/feeds/<id>       { armed: bool }
    DELETE /api/feeds/<id>
    GET    /video_feed/<id>      -> MJPEG stream

    GET    /api/alerts?filter=all|high|med
    DELETE /api/alerts/<id>
    DELETE /api/alerts           -> clear all

    GET    /api/settings
    PUT    /api/settings         { ...partial settings }

WebSocket events (Socket.IO, same host:port):
    "new_alert"     -> full alert object, pushed the instant one fires
    "feed_status"   -> { feed_id, status } when a feed flips normal/flagged
"""

import time
import base64
import numpy as np
import cv2
from flask import Flask, jsonify, request, Response, send_from_directory
from flask_cors import CORS
from flask_socketio import SocketIO

import database
import events
from camera_manager import manager

app = Flask(__name__)
CORS(app)  # harmless to keep even when same-origin — costs nothing

socketio = SocketIO(app, cors_allowed_origins="*", async_mode="threading")
events.init(socketio)


@app.route("/")
def serve_frontend():
    """Serves the frontend directly, so one URL (and one ngrok tunnel)
    gives judges the whole app — UI, API, and video stream together."""
    return send_from_directory(".", "tripwire.html")


@socketio.on("browser_frame")
def handle_browser_frame(data):
    """Receives one frame from a viewer's own browser camera (base64
    JPEG), runs it through that feed's detector, and sends back just
    the detection boxes — the browser draws them itself on a canvas
    over its own live video, so no re-encoded image needs to travel
    back over the wire."""
    feed_id = data.get("feed_id")
    image_b64 = data.get("image", "")
    print(f"[app] browser_frame received for feed {feed_id}, payload {len(image_b64)} chars")

    worker = manager.get_worker(feed_id)
    if worker is None or not hasattr(worker, "process_frame"):
        print(f"[app] browser_frame: no matching browser worker for feed {feed_id} (worker={worker})")
        return

    try:
        if "," in image_b64:
            image_b64 = image_b64.split(",", 1)[1]  # strip "data:image/jpeg;base64," prefix
        img_bytes = base64.b64decode(image_b64)
        np_arr = np.frombuffer(img_bytes, dtype=np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if frame is None:
            print(f"[app] browser_frame: cv2.imdecode returned None for feed {feed_id} — bad image data")
            return
        detections = worker.process_frame(frame)
        print(f"[app] browser_frame: {len(detections) if detections is not None else 'None (busy/dropped)'} detections for feed {feed_id}")
        if detections is not None:
            socketio.emit("browser_frame_result", {"feed_id": feed_id, "detections": detections})
    except Exception as e:
        print(f"[app] browser_frame error: {e}")


# ---------- Feeds ----------

@app.route("/api/feeds", methods=["GET"])
def list_feeds():
    return jsonify(database.get_all_feeds())


@app.route("/api/feeds", methods=["POST"])
def add_feed():
    body = request.get_json(force=True)
    name = body.get("name", "Untitled feed")
    feed_type = body.get("type")
    source = body.get("source")
    zone = body.get("zone", "none")
    zone_polygon = body.get("zone_polygon", [])  # optional: [[x,y], ...] normalized 0-1

    if feed_type not in ("webcam", "rtsp", "youtube", "browser"):
        return jsonify({"error": "type must be webcam, rtsp, youtube, or browser"}), 400
    if feed_type in ("rtsp", "youtube") and not source:
        return jsonify({"error": "source is required for rtsp/youtube feeds"}), 400

    feed = database.create_feed(name, feed_type, source or "Default camera device", zone, zone_polygon)
    manager.add_feed(feed)
    return jsonify(feed), 201


@app.route("/api/feeds/<feed_id>", methods=["PATCH"])
def update_feed(feed_id):
    body = request.get_json(force=True)
    allowed = {k: v for k, v in body.items() if k in ("armed", "name", "zone", "zone_polygon")}
    feed = database.update_feed(feed_id, allowed)
    if feed is None:
        return jsonify({"error": "feed not found"}), 404

    # armed toggle controls whether the camera hardware is actually
    # open — not just whether detection runs on top of it.
    if "armed" in allowed:
        if allowed["armed"]:
            manager.resume_feed(feed_id)
        else:
            manager.remove_feed(feed_id)

    return jsonify(feed)


@app.route("/api/feeds/<feed_id>", methods=["DELETE"])
def remove_feed(feed_id):
    manager.remove_feed(feed_id)
    database.delete_feed(feed_id)
    return "", 204


@app.route("/video_feed/<feed_id>")
def video_feed(feed_id):
    worker = manager.get_worker(feed_id)
    if worker is None:
        return jsonify({"error": "feed not active"}), 404

    def generate():
        while True:
            jpeg = worker.get_jpeg()
            if jpeg is not None:
                yield (b"--frame\r\n"
                       b"Content-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n")
            time.sleep(0.03)

    return Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")


# ---------- Alerts ----------

@app.route("/api/alerts", methods=["GET"])
def list_alerts():
    severity_filter = request.args.get("filter", "all")
    return jsonify(database.get_alerts(severity_filter))


@app.route("/api/alerts/<alert_id>", methods=["DELETE"])
def remove_alert(alert_id):
    database.delete_alert(alert_id)
    return "", 204


@app.route("/api/alerts", methods=["DELETE"])
def clear_all_alerts():
    database.clear_alerts()
    return "", 204


# ---------- Settings ----------

@app.route("/api/settings", methods=["GET"])
def get_settings():
    return jsonify(database.get_settings())


@app.route("/api/settings", methods=["PUT"])
def put_settings():
    body = request.get_json(force=True)
    settings = database.update_settings(body)

    # Master switch controls actual camera hardware for every feed —
    # disarming genuinely releases every camera, not just detection.
    if "armed" in body:
        if body["armed"]:
            for feed in database.get_all_feeds():
                manager.resume_feed(feed["id"])
        else:
            for feed_id in list(manager.workers.keys()):
                manager.remove_feed(feed_id)

    return jsonify(settings)


if __name__ == "__main__":
    # Deliberately NOT auto-starting every saved feed's camera here.
    # Feeds still show up in GET /api/feeds after a restart, but their
    # actual hardware (webcam/RTSP/YouTube) stays off until you arm
    # them again from the Feeds page — nothing turns on just because
    # the server process started.
    print("[tripwire] ready — feeds are listed but inactive until armed from the UI")
    socketio.run(app, host="0.0.0.0", port=5000, debug=False, use_reloader=False)