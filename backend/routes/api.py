# ============================================================
# SmartGate AI v4 — routes/api.py
# Purpose  : All REST API endpoints
# ============================================================

import os, io, csv, uuid, base64, json, logging, time, sys
import numpy as np
from datetime import datetime, timezone, timedelta
from functools import wraps
from pathlib import Path

import cv2, qrcode
from flask import Blueprint, request, jsonify, session, send_file, current_app

from database import db, Admin, Vehicle, GateEvent, Blacklist, Visitor
from detector  import clean_plate, detect_plate_yolo, estimate_plate_area, get_model_name, is_model_ready
from direction import infer_direction
from burst_select import direction_area_from_detection, select_consensus_detection
from plate_match import resolve_known_plate
from time_utils import APP_TZ, local_day_bounds, local_iso, parse_local_day, utcnow

logger = logging.getLogger(__name__)
api_bp = Blueprint("api", __name__, url_prefix="/api")


def login_required(f):
    @wraps(f)
    def inner(*a, **kw):
        if not session.get("admin_id"):
            return jsonify({"error": "Unauthorized"}), 401
        return f(*a, **kw)
    return inner


def decode_b64_frame(b64: str):
    if "base64," in b64:
        b64 = b64.split("base64,", 1)[1]
    nparr = np.frombuffer(base64.b64decode(b64), np.uint8)
    return cv2.imdecode(nparr, cv2.IMREAD_COLOR)


def parse_frames() -> tuple:
    """Parse one image or a burst from JSON/multipart. Returns (frames, error)."""
    try:
        if request.is_json:
            data = request.get_json(silent=True) or {}
            if isinstance(data.get("images"), list):
                frames = []
                for b64 in data["images"][:8]:
                    if b64:
                        frame = decode_b64_frame(b64)
                        if frame is not None:
                            frames.append(frame)
                return (frames, None) if frames else (None, "No valid images")

            b64 = data.get("image", "")
            if not b64:
                return None, "No image field"
            frame = decode_b64_frame(b64)
            return ([frame], None) if frame is not None else (None, "Image decode failed")

        elif "file" in request.files:
            nparr = np.frombuffer(request.files["file"].read(), np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            return ([frame], None) if frame is not None else (None, "Image decode failed")
        else:
            return None, "No image provided"
    except Exception as e:
        return None, str(e)


def parse_image() -> tuple:
    frames, err = parse_frames()
    if err:
        return None, err
    return frames[0], None


def frame_to_b64(frame) -> str | None:
    if frame is None: return None
    ret, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode() if ret else None


def save_frame(frame, subfolder: str, prefix: str) -> str | None:
    try:
        base  = Path(current_app.config.get("UPLOAD_FOLDER","uploads"))
        dest  = base / subfolder
        dest.mkdir(parents=True, exist_ok=True)
        fname = f"{prefix}_{int(utcnow().timestamp())}.jpg"
        path  = str(dest / fname)
        cv2.imwrite(path, frame)
        return path
    except Exception as e:
        logger.error(f"[Save] {e}")
        return None


def direction_area(det: dict):
    return direction_area_from_detection(det)


def frame_sharpness(frame) -> float:
    if frame is None or frame.size == 0:
        return 0.0
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def normalized_plate(value: str | None) -> str:
    return clean_plate(value or "")


def visitor_event_plate(visitor: Visitor) -> str:
    return normalized_plate(visitor.plate_number) or f"VISITOR{visitor.id:04d}"


def visitor_next_event_type(visitor: Visitor) -> str:
    plate = visitor_event_plate(visitor)
    last = GateEvent.query.filter_by(
        plate_number=plate,
        detect_method="visitor-qr",
    ).order_by(GateEvent.timestamp.desc()).first()
    return "EXIT" if last and last.event_type == "ENTRY" else "ENTRY"


def parse_visitor_token(value: str | None) -> str:
    text = (value or "").strip()
    prefix = "SMARTGATE:VISITOR:"
    if text.upper().startswith(prefix):
        return text[len(prefix):].strip()
    return text


# ══════════════════════════════════════════════════════════
# AUTH
# ══════════════════════════════════════════════════════════

@api_bp.post("/login")
def login():
    data     = request.get_json(silent=True) or {}
    username = data.get("username","").strip()
    password = data.get("password","")

    if not username or not password:
        return jsonify({"error":"Username and password required"}), 400

    admin = Admin.query.filter_by(username=username, is_active=True).first()

    if not admin:
        return jsonify({"error":"Invalid credentials"}), 401

    if admin.is_locked():
        return jsonify({"error":"Account locked due to too many failed attempts. Try later."}), 403

    if not admin.check_password(password):
        max_att = int(os.getenv("MAX_LOGIN_ATTEMPTS", 5))
        lock_m  = int(os.getenv("LOCKOUT_MINUTES",    15))
        admin.record_failed_login(max_att, lock_m)
        db.session.commit()
        remaining = max_att - (admin.login_attempts or 0)
        return jsonify({"error": f"Invalid credentials. {remaining} attempt(s) remaining."}), 401

    admin.record_login()
    db.session.commit()

    session.permanent        = True
    session["admin_id"]      = admin.id
    session["admin_name"]    = admin.username
    session["admin_role"]    = admin.role
    session["login_time"]    = utcnow().isoformat()

    logger.info(f"[Auth] Login: {admin.username}")
    return jsonify({"message":"Login successful","admin":admin.to_dict()})


@api_bp.post("/logout")
def logout():
    name = session.get("admin_name","unknown")
    session.clear()
    logger.info(f"[Auth] Logout: {name}")
    return jsonify({"message":"Logged out"})


@api_bp.get("/me")
@login_required
def me():
    admin = db.session.get(Admin, session["admin_id"])
    if not admin: session.clear(); return jsonify({"error":"Not found"}), 404
    return jsonify(admin.to_dict())


@api_bp.post("/change-password")
@login_required
def change_password():
    data  = request.get_json(silent=True) or {}
    cur   = data.get("current_password","")
    new_p = data.get("new_password","")
    if not cur or not new_p: return jsonify({"error":"Both fields required"}), 400
    if len(new_p) < 10:      return jsonify({"error":"Min 10 characters"}), 400
    admin = db.session.get(Admin, session["admin_id"])
    if not admin.check_password(cur): return jsonify({"error":"Current password wrong"}), 401
    admin.set_password(new_p)
    db.session.commit()
    return jsonify({"message":"Password changed"})


# ══════════════════════════════════════════════════════════
# SYSTEM STATUS
# ══════════════════════════════════════════════════════════

@api_bp.get("/status")
@login_required
def system_status():
    """Full system health including AI and camera status."""
    app_module = sys.modules.get("app") or sys.modules.get("__main__")
    _camera = getattr(app_module, "_camera", None)
    cam_health = _camera.get_health() if _camera else {"running":False,"fps":0,"error":"Not started"}

    return jsonify({
        "status":       "online",
        "active_model": get_model_name(),
        "model_ready":  is_model_ready(),
        "camera":       cam_health,
        "server_time":  local_iso(utcnow()),
        "timezone":     str(APP_TZ),
        "db_events":    GateEvent.query.count(),
        "db_vehicles":  Vehicle.query.count(),
    })


# ══════════════════════════════════════════════════════════
# DETECTION
# ══════════════════════════════════════════════════════════

@api_bp.post("/detect-plate")
@login_required
def detect_plate():
    frames, err = parse_frames()
    if err:
        return jsonify({"error": err}), 400

    detections = []
    observations = []
    last_error = None

    if len(frames) > 1:
        scored = [(idx, frame_sharpness(frame)) for idx, frame in enumerate(frames)]
        best_idx = max(scored, key=lambda item: item[1])[0]
        det = detect_plate_yolo(frames[best_idx])
        if det.get("error"):
            last_error = det["error"]
        else:
            detections.append({"order": best_idx, "frame": frames[best_idx], "det": det})
            if det.get("plate"):
                for idx, frame in enumerate(frames):
                    area = estimate_plate_area(frame)
                    if area:
                        observations.append({
                            "order": idx,
                            "plate": det.get("plate"),
                            "bbox": None,
                            "area": area,
                        })

        if not detections or not detections[0]["det"].get("plate"):
            fallback_indexes = [idx for idx, _ in scored if idx != best_idx]
            for idx in fallback_indexes[:1]:
                det = detect_plate_yolo(frames[idx])
                if det.get("error"):
                    last_error = det["error"]
                    continue
                detections.append({"order": idx, "frame": frames[idx], "det": det})
                if det.get("plate"):
                    break
    else:
        det = detect_plate_yolo(frames[0])
        if det.get("error"):
            last_error = det["error"]
        else:
            detections.append({"order": 0, "frame": frames[0], "det": det})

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
            }), 200
        return jsonify({"error": last_error or "Detection failed"}), 500
    best_frame = frames[best_order or 0]

    det        = best_det
    plate      = det.get("plate")
    confidence = det.get("confidence", 0.0)
    bbox       = det.get("bbox")
    cropped    = det.get("cropped_image")

    if det.get("error"):
        return jsonify({"error": det["error"]}), 500

    if not plate:
        return jsonify({"detected":False, "message":"No plate found", "timestamp":local_iso(utcnow())}), 200

    plate = resolve_known_plate(plate)
    det["plate"] = plate
    registered  = Vehicle.query.filter_by(plate_number=plate, is_active=True).first()
    blacklisted = Blacklist.query.filter_by(plate_number=plate).first()
    is_auth = registered  is not None
    is_bl   = blacklisted is not None
    direction = infer_direction(
        plate,
        bbox,
        sorted(observations, key=lambda item: item["order"]),
        area=direction_area(det),
    )

    # Save images
    det_path   = save_frame(best_frame,   "detections", plate)
    plate_path = save_frame(cropped, "plates",     plate) if cropped is not None else None

    # Update vehicle entry count
    if registered:
        registered.entry_count = (registered.entry_count or 0) + 1

    # Update blacklist trigger count
    if blacklisted:
        blacklisted.trigger_count = (blacklisted.trigger_count or 0) + 1

    event = GateEvent(
        plate_number     = plate,
        vehicle_id       = registered.id if registered else None,
        event_type       = direction["direction"],
        confidence       = confidence,
        image_path       = det_path,
        plate_image_path = plate_path,
        is_authorized    = is_auth,
        is_blacklisted   = is_bl,
        detect_method    = det.get("method"),
        detect_duration  = det.get("detect_duration_ms"),
        frame_id         = det.get("frame_id"),
        timestamp        = utcnow(),
    )
    db.session.add(event)
    db.session.commit()

    return jsonify({
        "detected":         True,
        "plate":            plate,
        "confidence":       round(confidence * 100, 1),
        "is_authorized":    is_auth,
        "is_blacklisted":   is_bl,
        "threat_level":     blacklisted.threat_level if blacklisted else None,
        "owner":            registered.owner_name   if registered else None,
        "vehicle_type":     registered.vehicle_type if registered else None,
        "phone":            registered.owner_phone  if registered else None,
        "owner_email":      registered.owner_email  if registered else None,
        "department":       registered.department   if registered else None,
        "designation":      registered.designation  if registered else None,
        "owner_id":         registered.owner_id     if registered else None,
        "owner_category":   registered.owner_category if registered else None,
        "make_model":       registered.make_model   if registered else None,
        "parking_slot":     registered.parking_slot if registered else None,
        "event_id":         event.id,
        "image_b64":        frame_to_b64(cropped),
        "timestamp":        local_iso(event.timestamp),
        "bbox":             bbox,
        "burst_frames":      len(frames),
        "method":           det.get("method"),
        "detect_duration_ms": det.get("detect_duration_ms"),
        "direction":        direction["direction"],
        "direction_method": direction["direction_method"],
        "direction_confidence": direction["direction_confidence"],
        "direction_ratio":  direction.get("direction_ratio"),
        "direction_samples": direction.get("direction_samples"),
    })


# ══════════════════════════════════════════════════════════
# VEHICLES
# ══════════════════════════════════════════════════════════

@api_bp.get("/vehicles")
@login_required
def get_vehicles():
    page     = request.args.get("page",  1,  type=int)
    per_page = request.args.get("limit", 20, type=int)
    q        = request.args.get("q",     "", type=str).strip()
    v_type   = request.args.get("type",  "", type=str).strip()
    sort_by  = request.args.get("sort",  "newest", type=str)

    query = Vehicle.query.filter_by(is_active=True)
    if q:
        query = query.filter(db.or_(
            Vehicle.plate_number.ilike(f"%{q}%"),
            Vehicle.owner_name.ilike(f"%{q}%"),
            Vehicle.owner_phone.ilike(f"%{q}%"),
            Vehicle.owner_email.ilike(f"%{q}%"),
            Vehicle.department.ilike(f"%{q}%"),
            Vehicle.designation.ilike(f"%{q}%"),
            Vehicle.owner_id.ilike(f"%{q}%"),
            Vehicle.owner_category.ilike(f"%{q}%"),
            Vehicle.make_model.ilike(f"%{q}%"),
            Vehicle.parking_slot.ilike(f"%{q}%"),
        ))
    if v_type:
        query = query.filter(Vehicle.vehicle_type == v_type)

    order = {
        "oldest": Vehicle.registered_at.asc(),
        "name":   Vehicle.owner_name.asc(),
    }.get(sort_by, Vehicle.registered_at.desc())

    pagination = query.order_by(order).paginate(page=page, per_page=per_page, error_out=False)
    return jsonify({"vehicles":[v.to_dict() for v in pagination.items],
                    "total":pagination.total,"pages":pagination.pages,"page":page})


@api_bp.post("/register-vehicle")
@login_required
def register_vehicle():
    data  = request.get_json(silent=True) or {}
    plate = normalized_plate(data.get("plate_number",""))
    if not plate: return jsonify({"error":"plate_number required"}), 400
    if len(plate) < 4: return jsonify({"error":"Plate too short"}), 400
    if Vehicle.query.filter_by(plate_number=plate).first():
        return jsonify({"error":"Already registered"}), 409

    v = Vehicle(
        plate_number = plate,
        owner_name   = data.get("owner_name","Unknown").strip(),
        owner_phone  = data.get("owner_phone","").strip(),
        owner_email  = data.get("owner_email","").strip(),
        department   = data.get("department","").strip(),
        designation  = data.get("designation","").strip(),
        owner_id     = data.get("owner_id","").strip(),
        owner_category = data.get("owner_category","").strip(),
        vehicle_type = data.get("vehicle_type","Car").strip(),
        make_model   = data.get("make_model","").strip(),
        color        = data.get("color","").strip(),
        address      = data.get("address","").strip(),
        emergency_contact = data.get("emergency_contact","").strip(),
        parking_slot = data.get("parking_slot","").strip(),
        notes        = data.get("notes","").strip(),
    )
    db.session.add(v); db.session.commit()
    return jsonify({"message":"Vehicle registered","vehicle":v.to_dict()}), 201


@api_bp.delete("/vehicles/<int:vid>")
@login_required
def delete_vehicle(vid):
    v = db.session.get(Vehicle, vid)
    if not v: return jsonify({"error":"Not found"}), 404
    db.session.delete(v); db.session.commit()
    return jsonify({"message":"Removed"})


# ══════════════════════════════════════════════════════════
# EVENTS
# ══════════════════════════════════════════════════════════

@api_bp.get("/gate-events")
@login_required
def gate_events():
    page     = request.args.get("page",        1,       type=int)
    per_page = request.args.get("limit",       50,      type=int)
    date_str = request.args.get("date",        None)
    ev_type  = request.args.get("type",        None)
    only_bl  = request.args.get("blacklisted", "false") == "true"

    query = GateEvent.query
    if date_str:
        try:
            start, end = parse_local_day(date_str)
            query = query.filter(GateEvent.timestamp.between(start, end))
        except ValueError: pass
    if ev_type: query = query.filter(GateEvent.event_type == ev_type.upper())
    if only_bl: query = query.filter(GateEvent.is_blacklisted == True)

    pag = query.order_by(GateEvent.timestamp.desc()).paginate(page=page, per_page=per_page, error_out=False)
    return jsonify({"events":[e.to_dict() for e in pag.items],"total":pag.total,"pages":pag.pages})


# ══════════════════════════════════════════════════════════
# ANALYTICS
# ══════════════════════════════════════════════════════════

@api_bp.get("/analytics")
@login_required
def analytics():
    today_start, today_end = local_day_bounds()

    total_today  = GateEvent.query.filter(GateEvent.timestamp.between(today_start, today_end)).count()
    auth_today   = GateEvent.query.filter(GateEvent.timestamp.between(today_start, today_end), GateEvent.is_authorized == True).count()
    bl_today     = GateEvent.query.filter(GateEvent.timestamp.between(today_start, today_end), GateEvent.is_blacklisted == True).count()
    total_veh    = Vehicle.query.filter_by(is_active=True).count()
    total_bl     = Blacklist.query.count()

    visitor_plates = {
        normalized_plate(row[0])
        for row in db.session.query(Visitor.plate_number)
        .filter(Visitor.plate_number.isnot(None), Visitor.plate_number != "")
        .all()
    }
    visitor_plates.discard("")
    visitor_events = GateEvent.query.filter(
        GateEvent.timestamp.between(today_start, today_end),
        GateEvent.event_type.in_(["ENTRY", "EXIT"]),
    ).all()
    visitor_seen = set()
    visitor_entries = set()
    visitor_exits = set()
    for event in visitor_events:
        plate = normalized_plate(event.plate_number)
        if not plate:
            continue
        is_visitor = plate in visitor_plates or (
            not event.is_authorized and not event.is_blacklisted
        )
        if not is_visitor:
            continue
        visitor_seen.add(plate)
        if event.event_type == "ENTRY":
            visitor_entries.add(plate)
        elif event.event_type == "EXIT":
            visitor_exits.add(plate)
    vis_today = len(visitor_seen)

    # Weekly entries
    week_start = today_start - timedelta(days=6)
    total_week = GateEvent.query.filter(GateEvent.timestamp >= week_start).count()

    # Avg confidence
    conf_rows = db.session.query(GateEvent.confidence).filter(
        GateEvent.timestamp.between(today_start, today_end), GateEvent.confidence > 0
    ).all()
    avg_conf = round(sum(r[0] for r in conf_rows) / len(conf_rows) * 100, 1) if conf_rows else 0

    # Hourly (today)
    hourly = []
    local_now = datetime.now(APP_TZ)
    local_midnight = local_now.replace(hour=0, minute=0, second=0, microsecond=0)
    for h in range(24):
        s_local = local_midnight + timedelta(hours=h)
        e_local = s_local + timedelta(hours=1)
        s = s_local.astimezone(timezone.utc).replace(tzinfo=None)
        e = e_local.astimezone(timezone.utc).replace(tzinfo=None)
        c = GateEvent.query.filter(GateEvent.timestamp.between(s, e)).count()
        hourly.append({"hour": h, "count": c})

    # 7-day trend
    weekly = []
    for d in range(6, -1, -1):
        ds_local = local_midnight - timedelta(days=d)
        de_local = ds_local + timedelta(days=1)
        ds = ds_local.astimezone(timezone.utc).replace(tzinfo=None)
        de = de_local.astimezone(timezone.utc).replace(tzinfo=None)
        c  = GateEvent.query.filter(GateEvent.timestamp.between(ds, de)).count()
        weekly.append({"date": ds_local.strftime("%d %b"), "count": c})

    recent = [e.to_dict() for e in GateEvent.query.order_by(GateEvent.timestamp.desc()).limit(15).all()]

    return jsonify({
        "today_entries":    total_today,
        "authorized_today": auth_today,
        "blocked_today":    bl_today,
        "visitors_today":   vis_today,
        "visitor_entries_today": len(visitor_entries),
        "visitor_exits_today":   len(visitor_exits),
        "week_entries":     total_week,
        "registered_count": total_veh,
        "blacklist_count":  total_bl,
        "avg_confidence":   avg_conf,
        "hourly":           hourly,
        "weekly":           weekly,
        "recent_events":    recent,
    })


# ══════════════════════════════════════════════════════════
# BLACKLIST
# ══════════════════════════════════════════════════════════

@api_bp.get("/blacklist")
@login_required
def get_blacklist():
    q = request.args.get("q","").strip()
    query = Blacklist.query
    if q: query = query.filter(Blacklist.plate_number.ilike(f"%{q}%"))
    items = query.order_by(Blacklist.added_at.desc()).all()
    return jsonify({"blacklist":[i.to_dict() for i in items]})


@api_bp.post("/blacklist")
@login_required
def add_blacklist():
    data  = request.get_json(silent=True) or {}
    plate = normalized_plate(data.get("plate_number",""))
    if not plate: return jsonify({"error":"plate_number required"}), 400
    if Blacklist.query.filter_by(plate_number=plate).first():
        return jsonify({"error":"Already blacklisted"}), 409

    item = Blacklist(
        plate_number = plate,
        reason       = data.get("reason","").strip(),
        threat_level = data.get("threat_level","medium"),
        added_by     = session.get("admin_name","admin"),
    )
    db.session.add(item); db.session.commit()
    return jsonify({"message":"Added to blacklist","item":item.to_dict()}), 201


@api_bp.delete("/blacklist/<int:bid>")
@login_required
def remove_blacklist(bid):
    item = db.session.get(Blacklist, bid)
    if not item: return jsonify({"error":"Not found"}), 404
    db.session.delete(item); db.session.commit()
    return jsonify({"message":"Removed"})


# ══════════════════════════════════════════════════════════
# VISITOR PASS
# ══════════════════════════════════════════════════════════

@api_bp.post("/visitor-pass")
@login_required
def create_visitor():
    data = request.get_json(silent=True) or {}
    name = data.get("name","").strip()
    if not name: return jsonify({"error":"name required"}), 400

    valid_hours = max(1, min(int(data.get("valid_hours", 24)), 168))
    token       = uuid.uuid4().hex

    visitor = Visitor(
        name         = name,
        phone        = data.get("phone","").strip(),
        purpose      = data.get("purpose","").strip(),
        host_name    = data.get("host_name","").strip(),
        plate_number = normalized_plate(data.get("plate_number","")),
        qr_token     = token,
        valid_until  = utcnow() + timedelta(hours=valid_hours),
        created_by   = session.get("admin_name","admin"),
    )
    db.session.add(visitor); db.session.commit()

    qr_img = qrcode.make(f"SMARTGATE:VISITOR:{token}")
    buf    = io.BytesIO(); qr_img.save(buf, format="PNG"); buf.seek(0)
    qr_b64 = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

    return jsonify({"message":"Pass created","visitor":visitor.to_dict(),"qr_image":qr_b64}), 201


@api_bp.get("/visitors")
@login_required
def list_visitors():
    visitors = Visitor.query.order_by(Visitor.valid_from.desc()).limit(100).all()
    return jsonify({"visitors":[v.to_dict() for v in visitors]})


@api_bp.post("/visitor-qr-detect")
@login_required
def detect_visitor_qr():
    frame, err = parse_image()
    if err:
        return jsonify({"error": err}), 400

    try:
        detector = cv2.QRCodeDetector()
        decoded, _, _ = detector.detectAndDecode(frame)

        if not decoded:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            decoded, _, _ = detector.detectAndDecode(gray)

        if not decoded:
            h, w = frame.shape[:2]
            if max(h, w) < 900:
                scale = 900 / max(h, w)
                bigger = cv2.resize(frame, (int(w * scale), int(h * scale)))
                decoded, _, _ = detector.detectAndDecode(bigger)

        return jsonify({"qr": decoded.strip() if decoded else ""})
    except Exception as e:
        logger.error(f"[VisitorQR] Decode failed: {e}")
        return jsonify({"error": "QR decode failed"}), 500


@api_bp.post("/visitor-scan")
@login_required
def scan_visitor():
    data = request.get_json(silent=True) or {}
    token = parse_visitor_token(data.get("qr") or data.get("token"))
    if not token:
        return jsonify({"error":"QR token required"}), 400

    visitor = Visitor.query.filter_by(qr_token=token).first()
    if not visitor:
        return jsonify({"error":"Visitor pass not found"}), 404

    now = utcnow()
    if visitor.valid_from > now:
        return jsonify({"error":"Visitor pass is not active yet"}), 400
    if visitor.valid_until < now:
        return jsonify({"error":"Visitor pass has expired"}), 400

    plate = visitor_event_plate(visitor)
    event_type = visitor_next_event_type(visitor)
    visitor.used = True
    visitor.used_at = now

    event = GateEvent(
        plate_number=plate,
        event_type=event_type,
        confidence=1.0,
        is_authorized=False,
        is_blacklisted=False,
        detect_method="visitor-qr",
        timestamp=now,
    )
    db.session.add(event)
    db.session.commit()

    return jsonify({
        "message": f"Visitor {event_type.lower()} registered",
        "visitor": visitor.to_dict(),
        "event": event.to_dict(),
        "event_type": event_type,
    })


# ══════════════════════════════════════════════════════════
# EXPORT
# ══════════════════════════════════════════════════════════

@api_bp.get("/export/events")
@login_required
def export_events_csv():
    events = GateEvent.query.order_by(GateEvent.timestamp.desc()).limit(10000).all()
    out    = io.StringIO()
    w      = csv.writer(out)
    w.writerow(["ID","Plate","Type","Conf%","Auth","BL","Method","Gate","Duration ms","Timestamp"])
    for e in events:
        w.writerow([e.id,e.plate_number,e.event_type,
                    round((e.confidence or 0)*100,1),
                    "Yes" if e.is_authorized else "No",
                    "Yes" if e.is_blacklisted else "No",
                    e.detect_method or "",e.gate_id or "GATE-1",
                    e.detect_duration or "",
                    local_iso(e.timestamp) or ""])
    out.seek(0)
    return send_file(io.BytesIO(out.getvalue().encode("utf-8-sig")),
                     mimetype="text/csv", as_attachment=True,
                     download_name=f"events_{utcnow().strftime('%Y%m%d_%H%M')}.csv")


@api_bp.get("/export/events/xlsx")
@login_required
def export_events_xlsx():
    try:
        import openpyxl
        from openpyxl.styles import Font, PatternFill, Alignment
    except ImportError:
        return jsonify({"error":"openpyxl not installed"}), 500

    events = GateEvent.query.order_by(GateEvent.timestamp.desc()).limit(10000).all()
    wb = openpyxl.Workbook(); ws = wb.active; ws.title = "Gate Events"
    hf = Font(bold=True, color="FFFFFF")
    hb = PatternFill("solid", fgColor="2563EB")
    cols = ["ID","Plate","Type","Conf%","Auth","Blacklisted","Method","Gate","Duration ms","Timestamp"]
    for ci, h in enumerate(cols, 1):
        cell = ws.cell(row=1, column=ci, value=h)
        cell.font = hf; cell.fill = hb; cell.alignment = Alignment(horizontal="center")

    red = PatternFill("solid", fgColor="FEE2E2")
    for ri, e in enumerate(events, 2):
        row_data = [e.id,e.plate_number,e.event_type,
                    round((e.confidence or 0)*100,1),
                    "Yes" if e.is_authorized else "No",
                    "Yes" if e.is_blacklisted else "No",
                    e.detect_method or "",e.gate_id or "GATE-1",
                    e.detect_duration or "",
                    local_iso(e.timestamp) or ""]
        for ci, val in enumerate(row_data, 1):
            cell = ws.cell(row=ri, column=ci, value=val)
            if e.is_blacklisted: cell.fill = red

    for col in ws.columns:
        ws.column_dimensions[col[0].column_letter].width = min(
            max(len(str(c.value or "")) for c in col) + 4, 40)

    buf = io.BytesIO(); wb.save(buf); buf.seek(0)
    return send_file(buf,
        mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        as_attachment=True,
        download_name=f"events_{utcnow().strftime('%Y%m%d_%H%M')}.xlsx")


@api_bp.get("/export/vehicles")
@login_required
def export_vehicles():
    veh = Vehicle.query.filter_by(is_active=True).order_by(Vehicle.registered_at.desc()).all()
    out = io.StringIO(); w = csv.writer(out)
    w.writerow([
        "ID","Plate","Owner","Phone","Email","Department","Designation",
        "Owner ID","Category","Type","Make/Model","Color","Parking Slot",
        "Emergency Contact","Address","Entries","Registered","Notes"
    ])
    for v in veh:
        w.writerow([v.id,v.plate_number,v.owner_name,v.owner_phone or "",
                    v.owner_email or "",v.department or "",v.designation or "",
                    v.owner_id or "",v.owner_category or "",v.vehicle_type,
                    v.make_model or "",v.color or "",v.parking_slot or "",
                    v.emergency_contact or "",v.address or "",v.entry_count or 0,
                    local_iso(v.registered_at) or "",
                    v.notes or ""])
    out.seek(0)
    return send_file(io.BytesIO(out.getvalue().encode("utf-8-sig")),
                     mimetype="text/csv", as_attachment=True,
                     download_name=f"vehicles_{utcnow().strftime('%Y%m%d_%H%M')}.csv")
