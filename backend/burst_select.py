import os
from difflib import SequenceMatcher

from direction import detection_area


MIN_SINGLE_DETECTION_OCR_CONF = float(os.getenv("MIN_SINGLE_DETECTION_OCR_CONF", "0.68"))


def plate_similarity(left: str | None, right: str | None) -> float:
    if not left or not right:
        return 0.0
    left = left.upper().strip()
    right = right.upper().strip()
    if left == right:
        return 1.0
    if min(len(left), len(right)) < 4:
        return 0.0
    return SequenceMatcher(None, left, right).ratio()


def is_similar_plate(left: str | None, right: str | None) -> bool:
    return plate_similarity(left, right) >= 0.78


def direction_area_from_detection(det: dict):
    if det.get("bbox"):
        return None
    return det.get("crop_area") or det.get("ocr_area")


def observation_from_detection(order: int, det: dict) -> dict:
    return {
        "order": order,
        "plate": det.get("plate"),
        "bbox": det.get("bbox"),
        "area": direction_area_from_detection(det),
    }


def ocr_score(det: dict) -> float:
    return float(det.get("ocr_confidence") or det.get("confidence") or 0.0)


def detection_score(det: dict) -> float:
    if not det.get("plate"):
        return float(det.get("confidence") or 0.0) * 0.25
    return 1.0 + ocr_score(det)


def select_consensus_detection(items: list[dict]) -> tuple[dict | None, list[dict], int | None]:
    valid_items = [item for item in items if item.get("det") and not item["det"].get("error")]
    plate_items = [item for item in valid_items if item["det"].get("plate")]
    if not plate_items:
        if not valid_items:
            return None, [], None
        best = max(valid_items, key=lambda item: detection_score(item["det"]))
        return best["det"], [], best.get("order")

    clusters: list[dict] = []
    for item in plate_items:
        plate = item["det"].get("plate")
        target = None
        for cluster in clusters:
            if is_similar_plate(plate, cluster["plate"]):
                target = cluster
                break
        if target is None:
            target = {"plate": plate, "items": []}
            clusters.append(target)
        target["items"].append(item)

    def cluster_score(cluster: dict) -> float:
        count = len(cluster["items"])
        total_ocr = sum(ocr_score(item["det"]) for item in cluster["items"])
        spread = cluster["items"][-1]["order"] - cluster["items"][0]["order"] if count > 1 else 0
        return (count * 2.0) + total_ocr + (spread * 0.05)

    best_cluster = max(clusters, key=cluster_score)
    best_item = max(best_cluster["items"], key=lambda item: detection_score(item["det"]))
    if len(valid_items) >= 2 and len(best_cluster["items"]) == 1 and ocr_score(best_item["det"]) < MIN_SINGLE_DETECTION_OCR_CONF:
        return None, [], None

    best_item["det"]["burst_match_count"] = len(best_cluster["items"])
    best_item["det"]["burst_candidate_count"] = len(plate_items)
    observations = [
        observation_from_detection(item["order"], item["det"])
        for item in best_cluster["items"]
    ]

    return best_item["det"], observations, best_item.get("order")
