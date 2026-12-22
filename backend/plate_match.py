import os

from burst_select import plate_similarity
from database import Blacklist, Vehicle, Visitor
from detector import clean_plate


KNOWN_PLATE_MATCH_THRESHOLD = float(os.getenv("KNOWN_PLATE_MATCH_THRESHOLD", "0.86"))


def known_plate_candidates() -> set[str]:
    candidates = set()

    for row in Vehicle.query.filter_by(is_active=True).with_entities(Vehicle.plate_number).all():
        candidates.add(clean_plate(row[0] or ""))

    for row in Blacklist.query.with_entities(Blacklist.plate_number).all():
        candidates.add(clean_plate(row[0] or ""))

    for row in Visitor.query.with_entities(Visitor.plate_number).filter(
        Visitor.plate_number.isnot(None),
        Visitor.plate_number != "",
    ).all():
        candidates.add(clean_plate(row[0] or ""))

    candidates.discard("")
    return candidates


def resolve_known_plate(plate: str | None) -> str:
    normalized = clean_plate(plate or "")
    if not normalized:
        return ""

    candidates = known_plate_candidates()
    if normalized in candidates:
        return normalized

    best_plate = normalized
    best_score = 0.0
    for candidate in candidates:
        if abs(len(candidate) - len(normalized)) > 1:
            continue
        score = plate_similarity(normalized, candidate)
        if score > best_score:
            best_plate = candidate
            best_score = score

    return best_plate if best_score >= KNOWN_PLATE_MATCH_THRESHOLD else normalized
