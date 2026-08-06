# ============================================================
# SmartGate AI v4 — app.py
# Purpose  : Flask application entry point
# Features : Session management, scheduler, error handlers
# ============================================================

import os, base64, logging
from pathlib import Path
from datetime import timedelta, datetime, timezone

import cv2
import numpy as np
from dotenv import load_dotenv
from flask import Flask, send_from_directory, Response, request, jsonify, redirect, session
from flask_socketio import SocketIO, emit
from flask_cors import CORS

# Load environment variables FIRST
load_dotenv(Path(__file__).parent / ".env")

from database      import db, init_db, Visitor
from camera_config import CameraStream, CameraSettings, build_ip_cam_url, mjpeg_generator
from detector      import detect_plate_yolo, annotate_frame
from routes.api    import api_bp

# ── Logging ───────────────────────────────────────────────
logging.basicConfig(
    level   = logging.INFO,
    format  = "%(asctime)s  [%(levelname)-8s]  %(name)s: %(message)s",
    datefmt = "%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ── Paths ─────────────────────────────────────────────────
BASE_DIR     = Path(__file__).parent
FRONTEND_DIR = BASE_DIR.parent / "frontend"
DB_PATH      = BASE_DIR.parent / "db" / "gate_system.db"
UPLOAD_DIR   = BASE_DIR.parent / "uploads"
LOG_DIR      = BASE_DIR.parent / "logs"

for d in [UPLOAD_DIR, LOG_DIR, BASE_DIR.parent / "db"]:
    d.mkdir(parents=True, exist_ok=True)
for sub in ["detections","plates","blacklist","visitors"]:
    (UPLOAD_DIR / sub).mkdir(parents=True, exist_ok=True)


# ── App factory ───────────────────────────────────────────
def create_app() -> Flask:
    app = Flask(
        __name__,
        template_folder = str(FRONTEND_DIR),
        static_folder   = str(FRONTEND_DIR),
        static_url_path = "",
    )

    app.secret_key = os.getenv("SECRET_KEY", "smartgate-v4-change-this")
    session_hrs    = int(os.getenv("SESSION_HOURS", 8))

    app.config.update(
        PERMANENT_SESSION_LIFETIME  = timedelta(hours=session_hrs),
        SESSION_COOKIE_HTTPONLY     = True,
        SESSION_COOKIE_SAMESITE     = "Lax",
        SQLALCHEMY_DATABASE_URI     = f"sqlite:///{DB_PATH}",
        SQLALCHEMY_TRACK_MODIFICATIONS = False,
        UPLOAD_FOLDER               = str(UPLOAD_DIR),
        MAX_CONTENT_LENGTH          = 20 * 1024 * 1024,  # 20 MB
    )

    db.init_app(app)
    CORS(app, supports_credentials=True)
    app.register_blueprint(api_bp)
    init_db(app)

    return app


app      = create_app()
socketio = SocketIO(app, cors_allowed_origins="*", async_mode="eventlet")

# ── Global camera (single shared instance) ───────────────
_camera: CameraStream | None = None

# ── Scheduler (auto cleanup) ─────────────────────────────
try:
    from apscheduler.schedulers.background import BackgroundScheduler

    def cleanup_expired_visitors():
        """Mark expired visitor passes as used."""
        try:
            with app.app_context():
                now     = datetime.now(timezone.utc)
                expired = Visitor.query.filter(
                    Visitor.used == False,
                    Visitor.valid_until < now
                ).count()
                if expired:
                    logger.info(f"[Scheduler] {expired} expired visitor passes found")
        except Exception as e:
            logger.error(f"[Scheduler] cleanup error: {e}")

    def cleanup_old_uploads():
        """Delete upload files older than CLEANUP_DAYS days."""
        try:
            days    = int(os.getenv("CLEANUP_DAYS", 30))
            cutoff  = datetime.now().timestamp() - (days * 86400)
            deleted = 0
            for sub in ["detections","plates"]:
                folder = UPLOAD_DIR / sub
                if folder.exists():
                    for f in folder.iterdir():
                        if f.stat().st_mtime < cutoff:
                            f.unlink(missing_ok=True)
                            deleted += 1
            if deleted:
                logger.info(f"[Scheduler] Deleted {deleted} old upload files")
        except Exception as e:
            logger.error(f"[Scheduler] upload cleanup error: {e}")

    scheduler = BackgroundScheduler()
    scheduler.add_job(cleanup_expired_visitors, "interval", hours=1,   id="cleanup_visitors")
    scheduler.add_job(cleanup_old_uploads,      "interval", hours=24,  id="cleanup_uploads")
    scheduler.start()
    logger.info("[Scheduler] Started background jobs")

except ImportError:
    logger.warning("[Scheduler] apscheduler not installed — cleanup disabled")


# ── Error handlers ────────────────────────────────────────
@app.errorhandler(404)
def not_found(e):
    if request.path.startswith("/api/"):
        return jsonify({"error":"Endpoint not found"}), 404
    return redirect("/")

@app.errorhandler(413)
def too_large(e):
    return jsonify({"error":"File too large — max 20 MB"}), 413

@app.errorhandler(500)
def server_error(e):
    logger.error(f"500: {e}")
    return jsonify({"error":"Internal server error"}), 500


# ══════════════════════════════════════════════════════════
# PAGE ROUTES
# ══════════════════════════════════════════════════════════

@app.route("/")
def index():
    if session.get("admin_id"): return redirect("/dashboard")
    return send_from_directory(str(FRONTEND_DIR), "login.html")

@app.route("/dashboard")
def dashboard():
    if not session.get("admin_id"): return redirect("/")
    return send_from_directory(str(FRONTEND_DIR), "dashboard.html")

@app.route("/vehicles-page")
def vehicles_page():
    if not session.get("admin_id"): return redirect("/")
    return send_from_directory(str(FRONTEND_DIR), "vehicles.html")

@app.route("/events-page")
def events_page():
    if not session.get("admin_id"): return redirect("/")
    return send_from_directory(str(FRONTEND_DIR), "events.html")

@app.route("/uploads/<path:filename>")
def uploaded_file(filename):
    return send_from_directory(str(UPLOAD_DIR), filename)


# ══════════════════════════════════════════════════════════
# CAMERA ROUTES
# ══════════════════════════════════════════════════════════

@app.route("/camera/start", methods=["POST"])
def start_camera():
    global _camera
    data   = request.get_json(silent=True) or {}
    source = data.get("source", 0)

    if data.get("ip"):
        ip   = data["ip"].strip()
        port = int(data.get("port", 8080))
        if not ip:
            return jsonify({"error":"IP address required"}), 400
        source = build_ip_cam_url(ip, port)

    if isinstance(source, str) and source.isdigit():
        source = int(source)

    if _camera and _camera.is_running():
        _camera.stop()

    _camera = CameraStream(CameraSettings(source=source))
    _camera.start()

    return jsonify({"message":"Camera started","source":str(source)})


@app.route("/camera/stop", methods=["POST"])
def stop_camera():
    global _camera
    if _camera:
        _camera.stop(); _camera = None
    return jsonify({"message":"Camera stopped"})


@app.route("/camera/status")
def camera_status():
    global _camera
    if _camera:
        return jsonify(_camera.get_health())
    return jsonify({"running":False,"fps":0,"error":None,"source":"none"})


@app.route("/video-feed")
def video_feed():
    global _camera
    if not _camera or not _camera.is_running():
        return jsonify({"error":"Camera not running"}), 503
    return Response(
        mjpeg_generator(_camera, quality=60),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/capture-detect", methods=["POST"])
def capture_and_detect():
    global _camera
    if not _camera:
        return jsonify({"error":"Camera not started"}), 400
    if not _camera.is_running():
        return jsonify({"error":_camera.get_error() or "Camera lost"}), 503

    frame = _camera.get_frame()
    if frame is None:
        return jsonify({"error":"No frame yet — wait a moment"}), 400

    from database import Blacklist as BL
    det = detect_plate_yolo(frame)

    if det.get("error"):
        return jsonify({"error":det["error"]}), 500

    if det.get("plate"):
        is_bl = BL.query.filter_by(plate_number=det["plate"]).first() is not None
        fps   = _camera.get_fps()
        ann   = annotate_frame(frame, det["plate"], det.get("bbox"),
                               det["confidence"], is_bl, fps, det.get("detect_duration_ms",0))
        _, buf = cv2.imencode(".jpg", ann, [cv2.IMWRITE_JPEG_QUALITY, 75])
        b64    = "data:image/jpeg;base64," + base64.b64encode(buf).decode()
        socketio.emit("plate_detected", {
            "plate":            det["plate"],
            "confidence":       round(det["confidence"]*100,1),
            "image_b64":        b64,
            "method":           det.get("method",""),
            "is_blacklisted":   is_bl,
            "detect_duration_ms": det.get("detect_duration_ms",0),
        })

    return jsonify(det)


# ══════════════════════════════════════════════════════════
# SOCKET.IO
# ══════════════════════════════════════════════════════════

@socketio.on("connect")
def on_connect():
    emit("server_status",{"status":"connected","version":"4.0"})

@socketio.on("disconnect")
def on_disconnect():
    logger.info(f"[WS] Disconnected: {request.sid}")


# ══════════════════════════════════════════════════════════
# RUN
# ══════════════════════════════════════════════════════════
if __name__ == "__main__":
    print()
    print("╔══════════════════════════════════════════════════════╗")
    print("║  SmartGate AI v4 — Elite Professional Edition        ║")
    print("║  URL   : http://localhost:5000                        ║")
    print("║  Login : admin / smartgate123                        ║")
    print("║  Custom model: backend/models/license_plate_detector.pt ║")
    print("╚══════════════════════════════════════════════════════╝")
    print()
socketio.run(app, host="0.0.0.0", port=8000, debug=True, use_reloader=False)