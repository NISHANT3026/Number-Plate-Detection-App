# ============================================================
# SmartGate AI v4 — app.py
# Purpose  : Flask application entry point
# Features : Session management, scheduler, error handlers
# ============================================================

import os, time, base64, logging
from pathlib import Path
from datetime import timedelta, datetime, timezone
from functools import wraps

import cv2
import numpy as np
from dotenv import load_dotenv
from threading import Thread
from flask import Flask, send_from_directory, Response, request, jsonify, redirect, session
from flask_socketio import SocketIO, emit
from flask_cors import CORS

# Load environment variables FIRST
load_dotenv(Path(__file__).parent / ".env")

from database      import db, init_db, Visitor, Vehicle, GateEvent, Blacklist
from camera_config import CameraStream, CameraSettings, build_ip_cam_url, mjpeg_generator
from detector      import detect_plate_yolo, annotate_frame, estimate_plate_area, warmup_models
from direction     import infer_direction
from burst_select  import direction_area_from_detection, select_consensus_detection
from plate_match   import resolve_known_plate
from time_utils    import local_iso, utcnow
from routes.api    import api_bp

# ── Logging ───────────────────────────────────────────────
logging.basicConfig(
    level   = logging.INFO,
    format  = "%(asctime)s  [%(levelname)-8s]  %(name)s: %(message)s",
    datefmt = "%H:%M:%S",
)
logger = logging.getLogger(__name__)


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def _env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _env_csv(name: str, default: str) -> list[str]:
    return [item.strip() for item in os.getenv(name, default).split(",") if item.strip()]


def _warmup_detector() -> None:
    try:
        logger.info("[Detector] Warming up models in background")
        warmup_models()
        logger.info("[Detector] Warmup complete")
    except Exception as e:
        logger.error(f"[Detector] Warmup failed: {e}")


def _start_detector_warmup() -> None:
    Thread(target=_warmup_detector, daemon=True).start()

# ── Paths ─────────────────────────────────────────────────
BASE_DIR     = Path(__file__).parent
FRONTEND_DIR = BASE_DIR.parent / "frontend"
DB_PATH      = BASE_DIR.parent / "db" / "gate_system.db"
UPLOAD_DIR   = BASE_DIR.parent / "uploads"
LOG_DIR      = BASE_DIR.parent / "logs"
SERVER_PORT  = _env_int("PORT", 5000)
DEFAULT_CAMERA_SOURCE = os.getenv("DEFAULT_CAMERA_SOURCE", "0")
BURST_FRAMES = _env_int("DETECTION_BURST_FRAMES", 5)
BURST_MS     = _env_int("DETECTION_BURST_MS", 300)
APP_DEBUG    = _env_bool("FLASK_DEBUG", False)
APP_ENV      = os.getenv("APP_ENV", "development").strip().lower()
ALLOWED_ORIGINS = _env_csv("ALLOWED_ORIGINS", f"http://localhost:{SERVER_PORT},http://127.0.0.1:{SERVER_PORT}")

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
    if APP_ENV == "production" and app.secret_key == "smartgate-v4-change-this":
        raise RuntimeError("Set a strong SECRET_KEY in backend/.env before production deployment.")
    session_hrs    = int(os.getenv("SESSION_HOURS", 8))

    app.config.update(
        PERMANENT_SESSION_LIFETIME  = timedelta(hours=session_hrs),
        SESSION_COOKIE_HTTPONLY     = True,
        SESSION_COOKIE_SAMESITE     = "Lax",
        SESSION_COOKIE_SECURE       = _env_bool("SESSION_COOKIE_SECURE", APP_ENV == "production"),
        SQLALCHEMY_DATABASE_URI     = f"sqlite:///{DB_PATH}",
        SQLALCHEMY_TRACK_MODIFICATIONS = False,
        UPLOAD_FOLDER               = str(UPLOAD_DIR),
        MAX_CONTENT_LENGTH          = 20 * 1024 * 1024,  # 20 MB
    )

    db.init_app(app)
    CORS(app, supports_credentials=True, origins=ALLOWED_ORIGINS)
    app.register_blueprint(api_bp)
    init_db(app)

    @app.after_request
    def add_security_headers(resp):
        resp.headers.setdefault("X-Content-Type-Options", "nosniff")
        resp.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
        resp.headers.setdefault("Referrer-Policy", "same-origin")
        resp.headers.setdefault("Permissions-Policy", "camera=(self), microphone=()")
        if APP_ENV == "production":
            resp.headers.setdefault("Cache-Control", "no-store")
        return resp

    return app


app      = create_app()
socketio = SocketIO(app, cors_allowed_origins=ALLOWED_ORIGINS, async_mode="eventlet")

# ── Global camera (single shared instance) ───────────────
_camera: CameraStream | None = None


def login_required_page(f):
    @wraps(f)
    def inner(*args, **kwargs):
        if not session.get("admin_id"):
            if request.path.startswith("/api/") or request.path.startswith("/camera/") or request.path in {"/video-feed", "/capture-detect"}:
                return jsonify({"error": "Unauthorized"}), 401
            return redirect("/")
        return f(*args, **kwargs)
    return inner

# ── Scheduler (auto cleanup) ─────────────────────────────
try:
    from apscheduler.schedulers.background import BackgroundScheduler

    def cleanup_expired_visitors():
        """Mark expired visitor passes as used."""
        try:
            with app.app_context():
                now     = utcnow()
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


def _sharpness_score(frame) -> float:
    if frame is None or frame.size == 0:
        return 0.0
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _json_safe_detection(det: dict) -> dict:
    return {
        k: v for k, v in det.items()
        if k not in {"cropped_image", "full_frame"}
    }


def _direction_area(det: dict):
    return direction_area_from_detection(det)


def _save_capture(frame, subfolder: str, plate: str) -> str | None:
    try:
        folder = UPLOAD_DIR / subfolder
        folder.mkdir(parents=True, exist_ok=True)
        safe_plate = "".join(c for c in plate if c.isalnum() or c in (" ", "-", "_")).strip()
        path = folder / f"{safe_plate}_{int(utcnow().timestamp())}.jpg"
        return str(path) if cv2.imwrite(str(path), frame) else None
    except Exception as e:
        logger.error(f"[Capture Save] {e}")
        return None


def _collect_burst_frames(cam: CameraStream) -> list:
    frames = []
    deadline = time.perf_counter() + (BURST_MS / 1000)
    interval = max(0.01, (BURST_MS / 1000) / max(BURST_FRAMES, 1))

    while len(frames) < BURST_FRAMES and time.perf_counter() < deadline:
        frame = cam.get_frame()
        if frame is not None:
            frames.append(frame)
        time.sleep(interval)

    return frames


# ══════════════════════════════════════════════════════════
# CAMERA ROUTES
# ══════════════════════════════════════════════════════════

@app.route("/camera/start", methods=["POST"])
@login_required_page
def start_camera():
    global _camera
    data   = request.get_json(silent=True) or {}
    source = data.get("source", DEFAULT_CAMERA_SOURCE)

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
@login_required_page
def stop_camera():
    global _camera
    if _camera:
        _camera.stop(); _camera = None
    return jsonify({"message":"Camera stopped"})


@app.route("/camera/status")
@login_required_page
def camera_status():
    global _camera
    if _camera:
        return jsonify(_camera.get_health())
    return jsonify({"running":False,"fps":0,"error":None,"source":"none"})


@app.route("/video-feed")
@login_required_page
def video_feed():
    global _camera
    if not _camera or not _camera.is_running():
        return jsonify({"error":"Camera not running"}), 503
    return Response(
        mjpeg_generator(_camera, quality=_camera.settings.jpeg_quality),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/capture-detect", methods=["POST"])
@login_required_page
def capture_and_detect():
    global _camera
    if not _camera:
        return jsonify({"error":"Camera not started"}), 400
    if not _camera.is_running():
        return jsonify({"error":_camera.get_error() or "Camera lost"}), 503

    frames = _collect_burst_frames(_camera)
    if not frames:
        return jsonify({"error":"No frame yet — wait a moment"}), 400

    scored_frames = [(idx, _sharpness_score(frame), frame) for idx, frame in enumerate(frames)]
    ranked_frames = sorted(scored_frames, key=lambda item: item[1], reverse=True)
    best_frame = ranked_frames[0][2]
    detections = []
    candidate_indexes = {0, len(frames) // 2, len(frames) - 1}

    best_idx = ranked_frames[0][0]
    det = detect_plate_yolo(best_frame)
    if not det.get("error"):
        detections.append({"order": best_idx, "frame": best_frame, "det": det})

    observations = []
    if det.get("plate"):
        for idx in range(len(frames)):
            area = estimate_plate_area(frames[idx])
            if area:
                observations.append({
                    "order": idx,
                    "plate": det.get("plate"),
                    "bbox": None,
                    "area": area,
                })

    if not detections or not detections[0]["det"].get("plate"):
        for idx in sorted(candidate_indexes):
            if idx == best_idx:
                continue
            candidate = frames[idx]
            det = detect_plate_yolo(candidate)
            if det.get("error"):
                continue
            detections.append({"order": idx, "frame": candidate, "det": det})
            if det.get("plate"):
                break

    if not observations:
        for item in detections:
            idx = item["order"]
            det = item["det"]
            if det.get("plate"):
                observations.append({
                    "order": idx,
                    "plate": det.get("plate"),
                    "bbox": det.get("bbox"),
                    "area": _direction_area(det),
                })

    best_det, consensus_observations, best_order = select_consensus_detection(detections)
    if not observations:
        observations = consensus_observations
    if best_det is None:
        if detections:
            return jsonify({
                "detected": False,
                "message": "Plate reading was too unstable to log",
                "timestamp": local_iso(utcnow()),
                "burst_frames": len(frames),
                "burst_ms": BURST_MS,
                "sharpness": round(_sharpness_score(best_frame), 1),
            }), 200
        best_det = detect_plate_yolo(best_frame)
    elif best_order is not None:
        best_frame = frames[best_order]

    if best_det.get("error"):
        return jsonify({"error":best_det["error"]}), 500

    det = best_det
    response = _json_safe_detection(det)
    response["detected"] = bool(det.get("plate"))
    response["timestamp"] = local_iso(utcnow())
    response["burst_frames"] = len(frames)
    response["burst_ms"] = BURST_MS
    response["sharpness"] = round(_sharpness_score(best_frame), 1)

    if det.get("plate"):
        plate = resolve_known_plate(det["plate"])
        det["plate"] = plate
        registered = Vehicle.query.filter_by(plate_number=plate, is_active=True).first()
        blacklisted = Blacklist.query.filter_by(plate_number=plate).first()
        is_auth = registered is not None
        is_bl = blacklisted is not None
        direction = infer_direction(
            plate,
            det.get("bbox"),
            sorted(observations, key=lambda item: item["order"]),
            area=_direction_area(det),
        )

        det_path = _save_capture(best_frame, "detections", plate)
        plate_path = None
        if det.get("cropped_image") is not None:
            plate_path = _save_capture(det["cropped_image"], "plates", plate)

        if registered:
            registered.entry_count = (registered.entry_count or 0) + 1
        if blacklisted:
            blacklisted.trigger_count = (blacklisted.trigger_count or 0) + 1

        event = GateEvent(
            plate_number=plate,
            vehicle_id=registered.id if registered else None,
            event_type=direction["direction"],
            confidence=det.get("confidence", 0.0),
            image_path=det_path,
            plate_image_path=plate_path,
            is_authorized=is_auth,
            is_blacklisted=is_bl,
            detect_method=det.get("method"),
            detect_duration=det.get("detect_duration_ms"),
            frame_id=det.get("frame_id"),
            timestamp=utcnow(),
        )
        db.session.add(event)
        db.session.commit()

        fps = _camera.get_fps()
        ann_src = det.get("full_frame") if det.get("full_frame") is not None else best_frame
        ann = annotate_frame(ann_src, plate, det.get("bbox"),
                             det["confidence"], is_bl, fps, det.get("detect_duration_ms",0))
        _, buf = cv2.imencode(".jpg", ann, [cv2.IMWRITE_JPEG_QUALITY, 75])
        b64 = "data:image/jpeg;base64," + base64.b64encode(buf).decode()

        response.update({
            "is_authorized": is_auth,
            "is_blacklisted": is_bl,
            "threat_level": blacklisted.threat_level if blacklisted else None,
            "owner": registered.owner_name if registered else None,
            "vehicle_type": registered.vehicle_type if registered else None,
            "phone": registered.owner_phone if registered else None,
            "owner_email": registered.owner_email if registered else None,
            "department": registered.department if registered else None,
            "designation": registered.designation if registered else None,
            "owner_id": registered.owner_id if registered else None,
            "owner_category": registered.owner_category if registered else None,
            "make_model": registered.make_model if registered else None,
            "parking_slot": registered.parking_slot if registered else None,
            "event_id": event.id,
            "image_path": det_path,
            "plate_image_path": plate_path,
            "direction": direction["direction"],
            "direction_method": direction["direction_method"],
            "direction_confidence": direction["direction_confidence"],
            "direction_ratio": direction.get("direction_ratio"),
            "direction_samples": direction.get("direction_samples"),
        })
        socketio.emit("plate_detected", {
            "plate":            plate,
            "confidence":       round(det["confidence"]*100,1),
            "image_b64":        b64,
            "method":           det.get("method",""),
            "is_authorized":    is_auth,
            "is_blacklisted":   is_bl,
            "threat_level":     blacklisted.threat_level if blacklisted else None,
            "owner":            registered.owner_name if registered else None,
            "vehicle_type":     registered.vehicle_type if registered else None,
            "phone":            registered.owner_phone if registered else None,
            "department":       registered.department if registered else None,
            "designation":      registered.designation if registered else None,
            "owner_id":         registered.owner_id if registered else None,
            "direction":        direction["direction"],
            "direction_method": direction["direction_method"],
            "direction_confidence": direction["direction_confidence"],
            "direction_ratio":  direction.get("direction_ratio"),
            "direction_samples": direction.get("direction_samples"),
            "detect_duration_ms": det.get("detect_duration_ms",0),
        })

    return jsonify(response)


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
    print("======================================================")
    print(" SmartGate AI v4 - Elite Professional Edition")
    print(f" URL   : http://localhost:{SERVER_PORT}")
    print(" Login : configured administrator account")
    print(" Custom model: backend/models/license_plate_detector.pt")
    print("======================================================")
    print()
    _start_detector_warmup()
    socketio.run(app, host="0.0.0.0", port=SERVER_PORT, debug=APP_DEBUG, use_reloader=False)
