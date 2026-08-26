"""
Thin bridge between camera_manager (which detects things) and app.py
(which owns the SocketIO instance). Avoids a circular import: app.py
imports camera_manager, so camera_manager can't import app.py back.
app.py calls events.init(socketio) once at startup; everything else
just calls emit_alert()/emit_feed_status() and doesn't care whether
a socket is attached yet.
"""

_socketio = None


def init(socketio_instance):
    global _socketio
    _socketio = socketio_instance


def emit_alert(alert):
    if _socketio:
        _socketio.emit("new_alert", alert)


def emit_feed_status(feed_id, status):
    if _socketio:
        _socketio.emit("feed_status", {"feed_id": feed_id, "status": status})