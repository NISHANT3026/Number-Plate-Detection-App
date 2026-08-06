# ============================================================
# SmartGate AI v4 — database.py
# Purpose  : SQLAlchemy models with werkzeug security
# Security : PBKDF2-SHA256 password hashing, login lockout
# ============================================================

from flask_sqlalchemy import SQLAlchemy
from datetime import datetime, timezone, timedelta
from werkzeug.security import generate_password_hash, check_password_hash

db = SQLAlchemy()


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


# ── Admins ────────────────────────────────────────────────
class Admin(db.Model):
    __tablename__ = "admins"

    id             = db.Column(db.Integer,     primary_key=True)
    username       = db.Column(db.String(80),  unique=True, nullable=False, index=True)
    email          = db.Column(db.String(120), unique=True, nullable=False)
    password_hash  = db.Column(db.String(255), nullable=False)
    role           = db.Column(db.String(20),  default="admin")
    is_active      = db.Column(db.Boolean,     default=True)
    login_attempts = db.Column(db.Integer,     default=0)
    locked_until   = db.Column(db.DateTime,    nullable=True)
    created_at     = db.Column(db.DateTime,    default=utcnow)
    last_login     = db.Column(db.DateTime,    nullable=True)
    login_count    = db.Column(db.Integer,     default=0)

    def set_password(self, raw: str):
        self.password_hash = generate_password_hash(raw)

    def check_password(self, raw: str) -> bool:
        return check_password_hash(self.password_hash, raw)

    def is_locked(self) -> bool:
        if self.locked_until and self.locked_until > utcnow():
            return True
        return False

    def record_login(self):
        self.last_login    = utcnow()
        self.login_count   = (self.login_count or 0) + 1
        self.login_attempts = 0
        self.locked_until  = None

    def record_failed_login(self, max_attempts: int = 5, lockout_mins: int = 15):
        self.login_attempts = (self.login_attempts or 0) + 1
        if self.login_attempts >= max_attempts:
            self.locked_until   = utcnow() + timedelta(minutes=lockout_mins)
            self.login_attempts = 0

    def to_dict(self) -> dict:
        return {
            "id":          self.id,
            "username":    self.username,
            "email":       self.email,
            "role":        self.role,
            "is_active":   self.is_active,
            "login_count": self.login_count,
            "created_at":  self.created_at.isoformat() if self.created_at else None,
            "last_login":  self.last_login.isoformat()  if self.last_login  else None,
        }


# ── Vehicles ──────────────────────────────────────────────
class Vehicle(db.Model):
    __tablename__ = "vehicles"

    id            = db.Column(db.Integer,    primary_key=True)
    plate_number  = db.Column(db.String(20), unique=True, nullable=False, index=True)
    owner_name    = db.Column(db.String(100), nullable=False)
    owner_phone   = db.Column(db.String(20),  nullable=True)
    vehicle_type  = db.Column(db.String(30),  default="Car")
    color         = db.Column(db.String(30),  nullable=True)
    is_active     = db.Column(db.Boolean,     default=True)
    registered_at = db.Column(db.DateTime,    default=utcnow)
    notes         = db.Column(db.Text,        nullable=True)
    entry_count   = db.Column(db.Integer,     default=0)   # total times seen

    events = db.relationship("GateEvent", backref="vehicle", lazy=True)

    def to_dict(self) -> dict:
        return {
            "id":            self.id,
            "plate_number":  self.plate_number,
            "owner_name":    self.owner_name,
            "owner_phone":   self.owner_phone,
            "vehicle_type":  self.vehicle_type,
            "color":         self.color,
            "is_active":     self.is_active,
            "registered_at": self.registered_at.isoformat() if self.registered_at else None,
            "notes":         self.notes,
            "entry_count":   self.entry_count or 0,
        }


# ── Blacklist ─────────────────────────────────────────────
class Blacklist(db.Model):
    __tablename__ = "blacklist"

    id           = db.Column(db.Integer,     primary_key=True)
    plate_number = db.Column(db.String(20),  unique=True, nullable=False, index=True)
    reason       = db.Column(db.String(200), nullable=True)
    threat_level = db.Column(db.String(20),  default="medium")
    added_by     = db.Column(db.String(80),  nullable=True)
    added_at     = db.Column(db.DateTime,    default=utcnow)
    trigger_count= db.Column(db.Integer,     default=0)

    def to_dict(self) -> dict:
        return {
            "id":            self.id,
            "plate_number":  self.plate_number,
            "reason":        self.reason,
            "threat_level":  self.threat_level,
            "added_by":      self.added_by,
            "added_at":      self.added_at.isoformat() if self.added_at else None,
            "trigger_count": self.trigger_count or 0,
        }


# ── Gate Events ───────────────────────────────────────────
class GateEvent(db.Model):
    __tablename__ = "gate_events"

    id              = db.Column(db.Integer,    primary_key=True)
    plate_number    = db.Column(db.String(20), nullable=False, index=True)
    vehicle_id      = db.Column(db.Integer,    db.ForeignKey("vehicles.id"), nullable=True)
    event_type      = db.Column(db.String(20), default="ENTRY")
    confidence      = db.Column(db.Float,      default=0.0)
    image_path      = db.Column(db.String(255), nullable=True)
    plate_image_path= db.Column(db.String(255), nullable=True)
    is_authorized   = db.Column(db.Boolean,    default=False)
    is_blacklisted  = db.Column(db.Boolean,    default=False)
    gate_id         = db.Column(db.String(20), default="GATE-1")
    detect_method   = db.Column(db.String(30), nullable=True)
    detect_duration = db.Column(db.Float,      nullable=True)  # ms
    frame_id        = db.Column(db.Integer,    nullable=True)
    timestamp       = db.Column(db.DateTime,   default=utcnow, index=True)

    def to_dict(self) -> dict:
        return {
            "id":               self.id,
            "plate_number":     self.plate_number,
            "vehicle_id":       self.vehicle_id,
            "event_type":       self.event_type,
            "confidence":       round((self.confidence or 0.0) * 100, 1),
            "image_path":       self.image_path,
            "plate_image_path": self.plate_image_path,
            "is_authorized":    self.is_authorized,
            "is_blacklisted":   self.is_blacklisted,
            "gate_id":          self.gate_id,
            "detect_method":    self.detect_method,
            "detect_duration":  self.detect_duration,
            "timestamp":        self.timestamp.isoformat() if self.timestamp else None,
        }


# ── Visitors ──────────────────────────────────────────────
class Visitor(db.Model):
    __tablename__ = "visitors"

    id           = db.Column(db.Integer,    primary_key=True)
    name         = db.Column(db.String(100), nullable=False)
    phone        = db.Column(db.String(20),  nullable=True)
    purpose      = db.Column(db.String(200), nullable=True)
    host_name    = db.Column(db.String(100), nullable=True)
    plate_number = db.Column(db.String(20),  nullable=True)
    qr_token     = db.Column(db.String(64),  unique=True, nullable=False, index=True)
    valid_from   = db.Column(db.DateTime,    default=utcnow)
    valid_until  = db.Column(db.DateTime,    nullable=False)
    used         = db.Column(db.Boolean,     default=False)
    used_at      = db.Column(db.DateTime,    nullable=True)
    created_by   = db.Column(db.String(80),  nullable=True)

    def is_valid(self) -> bool:
        now = utcnow()
        return (not self.used
                and self.valid_from  <= now
                and self.valid_until >= now)

    def to_dict(self) -> dict:
        return {
            "id":           self.id,
            "name":         self.name,
            "phone":        self.phone,
            "purpose":      self.purpose,
            "host_name":    self.host_name,
            "plate_number": self.plate_number,
            "qr_token":     self.qr_token,
            "valid_from":   self.valid_from.isoformat()  if self.valid_from  else None,
            "valid_until":  self.valid_until.isoformat() if self.valid_until else None,
            "used":         self.used,
            "used_at":      self.used_at.isoformat()     if self.used_at     else None,
            "is_valid":     self.is_valid(),
            "created_by":   self.created_by,
        }


# ── DB Init ───────────────────────────────────────────────
def init_db(app) -> None:
    with app.app_context():
        db.create_all()
        import os
        username = os.getenv("DEFAULT_ADMIN_USERNAME", "admin")
        password = os.getenv("DEFAULT_ADMIN_PASSWORD", "smartgate123")

        if not Admin.query.filter_by(username=username).first():
            admin = Admin(username=username, email="admin@smartgate.ai", role="admin")
            admin.set_password(password)
            db.session.add(admin)
            db.session.commit()
            print(f"[DB] ✓ Default admin created  →  {username} / {password}")
        else:
            print("[DB] ✓ Database ready.")
