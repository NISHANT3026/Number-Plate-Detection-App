# ============================================================
# SmartGate AI v4 — routes/api.py
# Purpose  : All REST API endpoints
# ============================================================

import os, io, csv, uuid, base64, json, logging, time
import numpy as np
from datetime import datetime, timezone, timedelta
from functools import wraps
from pathlib import Path

import cv2, qrcode
from flask import Blueprint, request, jsonify, session, send_file, current_app

from database import db, Admin, Vehicle, GateEvent, Blacklist, Visitor
from detector  import detect_plate_yolo, get_model_name, is_model_ready

logger = logging.getLogger(__name__)
api_bp = Blueprint("api", __name__, url_prefix="/api")


def utcnow(): return datetime.now(timezone.utc)


def login_required(f):
    @wraps(f)
    def inner(*a, **kw):
        if not session.get("admin_id"):
            return jsonify({"error": "Unauthorized"}), 401
        return f(*a, **kw)
    return inner


def parse_image() -> tuple:
    """Parse image from JSON or multipart. Returns (frame, error)."""
    try:
        if request.is_json:
            b64 = (request.get_json(silent=True) or {}).get("image", "")
            if not b64: return None, "No image field"
            if "base64," in b64: b64 = b64.split("base64,")[1]
            nparr = np.frombuffer(base64.b64decode(b64), np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        elif "file" in request.files:
            nparr = np.frombuffer(request.files["file"].read(), np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        else:
            return None, "No image provided"
        return (frame, None) if frame is not None else (None, "Image decode failed")
    except Exception as e:
        return None, str(e)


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
    if len(new_p) < 6:       return jsonify({"error":"Min 6 characters"}), 400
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
    from app import _camera   # import here to avoid circular
    cam_health = _camera.get_health() if _camera else {"running":False,"fps":0,"error":"Not started"}

    return jsonify({
        "status":       "online",
        "active_model": get_model_name(),
        "model_ready":  is_model_ready(),
        "camera":       cam_health,
        "server_time":  utcnow().isoformat(),
        "db_events":    GateEvent.query.count(),
        "db_vehicles":  Vehicle.query.count(),
    })


# ══════════════════════════════════════════════════════════
# DETECTION
# ══════════════════════════════════════════════════════════

@api_bp.post("/detect-plate")
@login_required
def detect_plate():
    frame, err = parse_image()
    if err:
        return jsonify({"error": err}), 400

    det        = detect_plate_yolo(frame)
    plate      = det.get("plate")
    confidence = det.get("confidence", 0.0)
    bbox       = det.get("bbox")
    cropped    = det.get("cropped_image")

    if det.get("error"):
        return jsonify({"error": det["error"]}), 500

    if not plate:
        return jsonify({"detected":False, "message":"No plate found", "timestamp":det["timestamp"]}), 200

    registered  = Vehicle.query.filter_by(plate_number=plate, is_active=True).first()
    blacklisted = Blacklist.query.filter_by(plate_number=plate).first()
    is_auth = registered  is not None
    is_bl   = blacklisted is not None

    # Save images
    det_path   = save_frame(frame,   "detections", plate)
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
        event_type       = "ALERT" if is_bl else "ENTRY",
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
        "event_id":         event.id,
        "image_b64":        frame_to_b64(cropped),
        "timestamp":        event.timestamp.isoformat(),
        "bbox":             bbox,
        "method":           det.get("method"),
        "detect_duration_ms": det.get("detect_duration_ms"),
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
    plate = data.get("plate_number","").strip().upper()
    if not plate: return jsonify({"error":"plate_number required"}), 400
    if len(plate) < 4: return jsonify({"error":"Plate too short"}), 400
    if Vehicle.query.filter_by(plate_number=plate).first():
        return jsonify({"error":"Already registered"}), 409

    v = Vehicle(
        plate_number = plate,
        owner_name   = data.get("owner_name","Unknown").strip(),
        owner_phone  = data.get("owner_phone","").strip(),
        vehicle_type = data.get("vehicle_type","Car").strip(),
        color        = data.get("color","").strip(),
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
            d     = datetime.strptime(date_str, "%Y-%m-%d")
            query = query.filter(GateEvent.timestamp.between(d, d + timedelta(days=1)))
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
    today = utcnow().replace(hour=0, minute=0, second=0, microsecond=0)

    total_today  = GateEvent.query.filter(GateEvent.timestamp >= today).count()
    auth_today   = GateEvent.query.filter(GateEvent.timestamp >= today, GateEvent.is_authorized == True).count()
    bl_today     = GateEvent.query.filter(GateEvent.timestamp >= today, GateEvent.is_blacklisted == True).count()
    vis_today    = GateEvent.query.filter(GateEvent.timestamp >= today, GateEvent.event_type == "VISITOR").count()
    total_veh    = Vehicle.query.filter_by(is_active=True).count()
    total_bl     = Blacklist.query.count()

    # Weekly entries
    week_start = today - timedelta(days=6)
    total_week = GateEvent.query.filter(GateEvent.timestamp >= week_start).count()

    # Avg confidence
    conf_rows = db.session.query(GateEvent.confidence).filter(
        GateEvent.timestamp >= today, GateEvent.confidence > 0
    ).all()
    avg_conf = round(sum(r[0] for r in conf_rows) / len(conf_rows) * 100, 1) if conf_rows else 0

    # Hourly (today)
    hourly = []
    for h in range(24):
        s = today + timedelta(hours=h)
        e = s + timedelta(hours=1)
        c = GateEvent.query.filter(GateEvent.timestamp.between(s, e)).count()
        hourly.append({"hour": h, "count": c})

    # 7-day trend
    weekly = []
    for d in range(6, -1, -1):
        ds = today - timedelta(days=d)
        de = ds + timedelta(days=1)
        c  = GateEvent.query.filter(GateEvent.timestamp.between(ds, de)).count()
        weekly.append({"date": ds.strftime("%d %b"), "count": c})

    recent = [e.to_dict() for e in GateEvent.query.order_by(GateEvent.timestamp.desc()).limit(15).all()]

    return jsonify({
        "today_entries":    total_today,
        "authorized_today": auth_today,
        "blocked_today":    bl_today,
        "visitors_today":   vis_today,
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
    plate = data.get("plate_number","").strip().upper()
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
        plate_number = data.get("plate_number","").upper().strip(),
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
                    e.timestamp.strftime("%Y-%m-%d %H:%M:%S") if e.timestamp else ""])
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
                    e.timestamp.strftime("%Y-%m-%d %H:%M:%S") if e.timestamp else ""]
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
    w.writerow(["ID","Plate","Owner","Phone","Type","Color","Entries","Registered","Notes"])
    for v in veh:
        w.writerow([v.id,v.plate_number,v.owner_name,v.owner_phone or "",
                    v.vehicle_type,v.color or "",v.entry_count or 0,
                    v.registered_at.strftime("%Y-%m-%d") if v.registered_at else "",
                    v.notes or ""])
    out.seek(0)
    return send_file(io.BytesIO(out.getvalue().encode("utf-8-sig")),
                     mimetype="text/csv", as_attachment=True,
                     download_name=f"vehicles_{utcnow().strftime('%Y%m%d_%H%M')}.csv")
