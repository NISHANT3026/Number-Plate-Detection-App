import os
from datetime import datetime, time, timezone
from zoneinfo import ZoneInfo


APP_TZ = ZoneInfo(os.getenv("APP_TIMEZONE", "Asia/Kolkata"))


def utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def as_utc(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def local_iso(dt: datetime | None) -> str | None:
    utc_dt = as_utc(dt)
    if utc_dt is None:
        return None
    return utc_dt.astimezone(APP_TZ).isoformat()


def local_day_bounds(day: datetime | None = None) -> tuple[datetime, datetime]:
    local_day = day.astimezone(APP_TZ) if day and day.tzinfo else datetime.now(APP_TZ)
    start_local = datetime.combine(local_day.date(), time.min, APP_TZ)
    end_local = datetime.combine(local_day.date(), time.max, APP_TZ)
    return (
        start_local.astimezone(timezone.utc).replace(tzinfo=None),
        end_local.astimezone(timezone.utc).replace(tzinfo=None),
    )


def parse_local_day(date_str: str) -> tuple[datetime, datetime]:
    day = datetime.strptime(date_str, "%Y-%m-%d").replace(tzinfo=APP_TZ)
    return local_day_bounds(day)

