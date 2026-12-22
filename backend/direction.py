import math
import os
import time
from collections import defaultdict, deque
from statistics import median


TRACKS = defaultdict(lambda: deque(maxlen=16))
MIN_CHANGE_RATIO = float(os.getenv("DIRECTION_MIN_CHANGE_RATIO", "0.045"))
STRONG_CHANGE_RATIO = float(os.getenv("DIRECTION_STRONG_CHANGE_RATIO", "0.08"))
TRACK_MAX_AGE_SECONDS = float(os.getenv("DIRECTION_TRACK_MAX_AGE_SECONDS", "18"))


def bbox_area(bbox) -> float | None:
    if not bbox or len(bbox) != 4:
        return None
    x1, y1, x2, y2 = bbox
    return max(0, x2 - x1) * max(0, y2 - y1)


def detection_area(bbox=None, area=None) -> float | None:
    if area:
        try:
            return float(area)
        except (TypeError, ValueError):
            pass
    return bbox_area(bbox)


def _sign(value: float) -> int:
    if value > 0:
        return 1
    if value < 0:
        return -1
    return 0


def _ordered_areas(plate: str | None, observations: list[dict] | None) -> list[tuple[float, float]]:
    raw = sorted(observations or [], key=lambda item: item.get("order", 0))
    matched = [
        item for item in raw
        if item.get("plate") and (not plate or item.get("plate") == plate)
    ]
    if len(matched) < 2:
        matched = raw

    areas: list[tuple[float, float]] = []
    for idx, item in enumerate(matched):
        value = detection_area(item.get("bbox"), item.get("area"))
        if value and value > 0:
            areas.append((float(item.get("order", idx)), float(value)))
    return areas


def _window_median(values: list[float], start: bool) -> float:
    if len(values) <= 2:
        return values[0] if start else values[-1]
    size = max(1, min(3, len(values) // 3 or 1))
    return float(median(values[:size] if start else values[-size:]))


def _slope_ratio(points: list[tuple[float, float]]) -> float:
    if len(points) < 3:
        return 0.0
    xs = [point[0] for point in points]
    min_x = min(xs)
    xs = [x - min_x for x in xs]
    ys = [math.log(max(point[1], 1.0)) for point in points]
    mean_x = sum(xs) / len(xs)
    mean_y = sum(ys) / len(ys)
    denom = sum((x - mean_x) ** 2 for x in xs)
    if denom <= 0:
        return 0.0
    slope = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys)) / denom
    span = max(xs) - min(xs)
    if span <= 0:
        return 0.0
    return math.exp(slope * span) - 1.0


def _burst_motion_ratio(points: list[tuple[float, float]]) -> tuple[float, str, float]:
    if len(points) < 2:
        return 0.0, "insufficient-burst", 0.0

    values = [area for _, area in points]
    start_area = _window_median(values, start=True)
    end_area = _window_median(values, start=False)
    endpoint_ratio = (end_area - start_area) / max(start_area, 1.0)
    slope_ratio = _slope_ratio(points)

    if len(points) >= 3 and _sign(endpoint_ratio) == _sign(slope_ratio):
        ratio = (endpoint_ratio * 0.65) + (slope_ratio * 0.35)
        agreement = 1.0
    elif len(points) >= 3 and abs(slope_ratio) > abs(endpoint_ratio) * 1.4:
        ratio = slope_ratio
        agreement = 0.65
    else:
        ratio = endpoint_ratio
        agreement = 0.75

    return ratio, "burst-trend", agreement


def _recent_track(plate: str | None, now: float) -> list[dict]:
    if not plate:
        return []
    return [
        item for item in TRACKS[plate]
        if now - item["time"] <= TRACK_MAX_AGE_SECONDS
    ]


def _track_motion_ratio(track: list[dict], area: float | None) -> tuple[float, str]:
    if not track or not area:
        return 0.0, "no-track"
    values = [item["area"] for item in track if item.get("area")]
    if not values:
        return 0.0, "no-track"
    previous = float(median(values[-3:]))
    return (area - previous) / max(previous, 1.0), "track-trend"


def _direction_from_ratio(ratio: float, method: str, agreement: float = 1.0) -> tuple[str | None, str, float]:
    magnitude = abs(ratio)
    if magnitude < MIN_CHANGE_RATIO:
        return None, method, max(0.45, min(0.58, 0.45 + magnitude))
    direction = "ENTRY" if ratio > 0 else "EXIT"
    label = "zoom-in" if ratio > 0 else "zoom-out"
    if method == "track-trend":
        label = f"{label}-track"
    elif magnitude >= STRONG_CHANGE_RATIO:
        label = f"{label}-strong"
    confidence = min(0.96, max(0.62, 0.58 + magnitude + (agreement * 0.08)))
    return direction, label, confidence


def infer_direction(
    plate: str | None,
    bbox,
    observations: list[dict] | None = None,
    area=None,
) -> dict:
    area = detection_area(bbox, area)
    now = time.time()
    points = _ordered_areas(plate, observations)

    ratio, method, agreement = _burst_motion_ratio(points)
    direction, direction_method, confidence = _direction_from_ratio(ratio, method, agreement)

    if direction is None:
        track = _recent_track(plate, now)
        track_ratio, track_method = _track_motion_ratio(track, area)
        direction, direction_method, confidence = _direction_from_ratio(track_ratio, track_method, 0.75)
        ratio = track_ratio

        if direction is None and track:
            last_direction = track[-1].get("direction")
            if last_direction in {"ENTRY", "EXIT"}:
                direction = last_direction
                direction_method = "recent-motion-hold"
                confidence = 0.56

    if direction is None:
        direction = "ENTRY"
        direction_method = "steady-default"
        confidence = 0.52

    if plate and area:
        TRACKS[plate].append({
            "time": now,
            "area": float(area),
            "direction": direction,
            "ratio": ratio,
        })

    return {
        "direction": direction,
        "direction_method": direction_method,
        "direction_confidence": round(confidence * 100, 1),
        "plate_area": round(area or 0, 1),
        "direction_ratio": round(ratio, 4),
        "direction_samples": len(points),
    }
