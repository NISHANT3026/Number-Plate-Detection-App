# ============================================================
# SmartGate AI v4 — detector.py
# Purpose  : Elite AI number plate detection engine
#
# Pipeline:
#   Frame → YOLO region detect → Crop → Multi-preprocess
#         → EasyOCR (all versions) → Validate → Score → Return
#
# Model priority:
#   1. backend/models/license_plate_detector.pt  (custom)
#   2. yolov8n.pt                                (fallback)
#   3. OpenCV contour                            (no-ML fallback)
# ============================================================

import os
import cv2
import re
import time
import logging
import numpy as np
from pathlib import Path
from threading import Lock
from datetime import datetime, timezone
from collections import deque

logger = logging.getLogger(__name__)

RUNTIME_CACHE_DIR = Path(__file__).resolve().parent.parent / ".runtime-cache"
(RUNTIME_CACHE_DIR / "ultralytics").mkdir(parents=True, exist_ok=True)
(RUNTIME_CACHE_DIR / "matplotlib").mkdir(parents=True, exist_ok=True)
(RUNTIME_CACHE_DIR / "easyocr").mkdir(parents=True, exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(RUNTIME_CACHE_DIR / "ultralytics"))
os.environ.setdefault("MPLCONFIGDIR", str(RUNTIME_CACHE_DIR / "matplotlib"))
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except (TypeError, ValueError):
        return default

# ── Optional heavy imports ────────────────────────────────
YOLO = None
easyocr = None
YOLO_AVAILABLE = None
EASYOCR_AVAILABLE = None

# ── Model paths ───────────────────────────────────────────
CUSTOM_MODEL_PATH = Path(__file__).parent / "models" / "license_plate_detector.pt"
FALLBACK_MODEL    = Path(__file__).parent / "yolov8n.pt"
DETECTION_CONF    = _env_float("DETECTION_CONF", 0.20)
DETECTION_MAX_WIDTH = _env_int("DETECTION_MAX_WIDTH", 960)
OCR_TARGET_HEIGHT = _env_int("OCR_TARGET_HEIGHT", 96)
OCR_MAX_VARIANTS = _env_int("OCR_MAX_VARIANTS", 2)
OCR_EARLY_EXIT_CONF = _env_float("OCR_EARLY_EXIT_CONF", 0.82)
OCR_ALLOWLIST = os.getenv("OCR_ALLOWLIST", "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")

# ── Thread-safe singleton ─────────────────────────────────
_lock        = Lock()
_yolo_model  = None
_ocr_reader  = None
_model_name  = "none"
_model_ready = False

# ── Duplicate suppression: ring buffer of recent plates ───
_recent_plates: deque = deque(maxlen=30)   # last 30 detections
_frame_counter: int   = 0


def _ensure_yolo_available() -> bool:
    global YOLO, YOLO_AVAILABLE
    if YOLO_AVAILABLE is not None:
        return YOLO_AVAILABLE
    try:
        from ultralytics import YOLO as yolo_cls
        YOLO = yolo_cls
        YOLO_AVAILABLE = True
    except ImportError:
        YOLO_AVAILABLE = False
        logger.warning("[Detector] ultralytics not installed")
    return YOLO_AVAILABLE


def _ensure_easyocr_available() -> bool:
    global easyocr, EASYOCR_AVAILABLE
    if EASYOCR_AVAILABLE is not None:
        return EASYOCR_AVAILABLE
    try:
        import easyocr as easyocr_module
        easyocr = easyocr_module
        EASYOCR_AVAILABLE = True
    except ImportError:
        EASYOCR_AVAILABLE = False
        logger.warning("[Detector] easyocr not installed")
    return EASYOCR_AVAILABLE


def _load_models() -> None:
    global _yolo_model, _ocr_reader, _model_name, _model_ready
    with _lock:
        if _yolo_model is None and _ensure_yolo_available():
            try:
                if CUSTOM_MODEL_PATH.exists():
                    _yolo_model = YOLO(str(CUSTOM_MODEL_PATH))
                    _model_name = CUSTOM_MODEL_PATH.name
                    print(f"[Detector] Custom plate model loaded: {_model_name}")
                else:
                    _yolo_model = YOLO(str(FALLBACK_MODEL))
                    _model_name = FALLBACK_MODEL.name
                    print(f"[Detector] Fallback model loaded: {_model_name}")
            except Exception as e:
                logger.error(f"[Detector] YOLO load failed: {e}")

        if _ocr_reader is None and _ensure_easyocr_available():
            try:
                _ocr_reader = easyocr.Reader(
                    ["en"],
                    gpu=False,
                    verbose=False,
                    model_storage_directory=str(RUNTIME_CACHE_DIR / "easyocr"),
                    user_network_directory=str(RUNTIME_CACHE_DIR / "easyocr"),
                )
                print("[Detector] EasyOCR loaded")
                _model_ready = True
            except Exception as e:
                logger.error(f"[Detector] EasyOCR load failed: {e}")


def warmup_models() -> None:
    _load_models()


def get_model_name() -> str:
    return _model_name

def is_model_ready() -> bool:
    return _model_ready


# ── Indian plate regex ────────────────────────────────────
_PLATE_PATTERNS = [
    re.compile(r"[A-Z]{2}\s?\d{1,2}\s?[A-Z]{1,3}\s?\d{1,4}"),
    re.compile(r"[A-Z]{2}\d{2}[A-Z]{1,3}\d{4}"),
    re.compile(r"\d{2}BH\d{4}[A-Z]{2}"),
    re.compile(r"[A-Z]{2}\d{2}[A-Z]{2}\d{4}"),
]

_TO_DIGIT = {
    "O": "0", "Q": "0", "D": "0",
    "I": "1", "L": "1", "T": "1",
    "Z": "2", "A": "4", "S": "5", "G": "6", "B": "8",
}
_TO_LETTER = {
    "0": "O", "1": "I", "2": "Z", "4": "A",
    "5": "S", "6": "G", "8": "B",
}


def _as_digits(text: str) -> str:
    return "".join(_TO_DIGIT.get(ch, ch) for ch in text)


def _as_letters(text: str) -> str:
    return "".join(_TO_LETTER.get(ch, ch) for ch in text)


def _format_standard_plate(raw: str) -> str | None:
    for district_len in (2, 1):
        for series_len in (3, 2, 1):
            if len(raw) != 2 + district_len + series_len + 4:
                continue
            p = 0
            state = _as_letters(raw[p:p + 2]); p += 2
            district = _as_digits(raw[p:p + district_len]); p += district_len
            series = _as_letters(raw[p:p + series_len]); p += series_len
            number = _as_digits(raw[p:p + 4])
            candidate = f"{state}{district}{series}{number}"
            if re.fullmatch(r"[A-Z]{2}\d{1,2}[A-Z]{1,3}\d{4}", candidate):
                return candidate
    return None


def _format_bh_plate(raw: str) -> str | None:
    if len(raw) != 10:
        return None
    candidate = (
        _as_digits(raw[:2])
        + _as_letters(raw[2:4])
        + _as_digits(raw[4:8])
        + _as_letters(raw[8:10])
    )
    if re.fullmatch(r"\d{2}BH\d{4}[A-Z]{2}", candidate):
        return candidate
    return None


def _plate_format_candidates(compact: str) -> list[str]:
    variants = [compact]
    if compact.startswith("IND"):
        variants.append(compact[3:])
    if "IND" in compact:
        variants.append(compact.replace("IND", "", 1))

    formatted = []
    for variant in variants:
        if not variant:
            continue
        candidate = _format_bh_plate(variant) or _format_standard_plate(variant)
        formatted.append(candidate or variant)
    return formatted


def clean_plate(raw: str) -> str:
    """Normalise OCR output to valid plate format."""
    compact = re.sub(r"[^A-Z0-9]", "", raw.upper().strip())
    if not compact:
        return ""
    candidates = _plate_format_candidates(compact)
    for candidate in candidates:
        if is_valid_plate(candidate):
            return candidate
    return candidates[0]


def is_valid_plate(text: str) -> bool:
    compact = re.sub(r"[^A-Z0-9]", "", text.upper().strip())
    if len(compact) < 4 or len(compact) > 16:
        return False
    for rx in _PLATE_PATTERNS:
        if rx.fullmatch(text) or rx.fullmatch(compact):
            return True
    if not 8 <= len(compact) <= 10:
        return False
    if not re.match(r"[A-Z]{2}", compact):
        return False
    letters = sum(1 for c in compact if c.isalpha())
    digits  = sum(1 for c in compact if c.isdigit())
    return letters >= 2 and digits >= 4


# ── OCR preprocessing pipeline ───────────────────────────
def preprocess_roi(roi: np.ndarray) -> list:
    """
    Return multiple processed versions of the plate ROI.
    Each version emphasises different features (contrast, edges, etc.)
    OCR runs on all versions — best result wins.
    """
    h, w = roi.shape[:2]
    if h == 0 or w == 0:
        return [roi]

    # Keep more character detail for moving plates, while preserving aspect ratio.
    target_h = max(80, OCR_TARGET_HEIGHT)
    scale = target_h / h
    roi   = cv2.resize(roi, (int(w * scale), target_h), interpolation=cv2.INTER_CUBIC)
    gray  = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    versions = []

    # A. Bilateral filter (edge-preserving denoising)
    bilat = cv2.bilateralFilter(gray, 9, 75, 75)
    versions.append(bilat)

    # B. CLAHE (Contrast Limited Adaptive Histogram Equalisation)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(4, 4))
    versions.append(clahe.apply(gray))

    # C. Sharpened original
    kernel = np.array([[0,-1,0],[-1,5,-1],[0,-1,0]])
    sharp  = cv2.filter2D(gray, -1, kernel)
    versions.append(sharp)

    # D. Gaussian blur + Otsu threshold
    blur  = cv2.GaussianBlur(gray, (3, 3), 0)
    _, ot = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    versions.append(ot)

    # E. Adaptive threshold (handles shadows / partial lighting)
    adp = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY, 11, 2)
    versions.append(adp)

    return versions[:max(1, OCR_MAX_VARIANTS)]


# ── Main detection function ───────────────────────────────
def detect_plate_yolo(frame: np.ndarray, frame_id: int = 0) -> dict:
    """
    Full detection pipeline.

    Returns dict with:
        plate, confidence, bbox, cropped_image, full_frame,
        method, timestamp, detect_duration_ms, frame_id, error
    """
    global _frame_counter
    _frame_counter += 1
    _load_models()

    t_start = time.perf_counter()

    result = {
        "plate":            None,
        "confidence":       0.0,
        "ocr_confidence":   0.0,
        "bbox":             None,
        "crop_area":        None,
        "ocr_area":         None,
        "cropped_image":    None,
        "full_frame":       frame,
        "method":           "none",
        "timestamp":        datetime.now(timezone.utc).isoformat(),
        "detect_duration_ms": 0.0,
        "frame_id":         frame_id or _frame_counter,
        "error":            None,
    }

    if frame is None or frame.size == 0:
        result["error"] = "Empty frame"
        return result

    try:
        # Resize very large frames for speed, but keep enough detail for moving plates.
        h, w = frame.shape[:2]
        max_w = max(640, DETECTION_MAX_WIDTH)
        if w > max_w:
            scale = max_w / w
            frame = cv2.resize(frame, (max_w, int(h * scale)))
            result["full_frame"] = frame

        # ── YOLO ──────────────────────────────────────────
        if _yolo_model is not None:
            dets      = _yolo_model(frame, verbose=False, conf=DETECTION_CONF)[0]
            best_conf = 0.0
            best_box  = None

            for box in dets.boxes:
                conf  = float(box.conf[0])
                cls   = int(box.cls[0])
                label = _yolo_model.names[cls].lower()
                is_tgt = any(k in label for k in [
                    "car","truck","bus","motor","plate","vehicle",
                    "licence","license","number","lp","anpr"
                ])
                if is_tgt and conf > best_conf:
                    best_conf = conf
                    best_box  = box.xyxy[0].cpu().numpy().astype(int)

            if best_box is not None:
                x1, y1, x2, y2 = best_box
                pad = max(8, int((x2 - x1) * 0.05))
                x1 = max(0, x1 - pad); y1 = max(0, y1 - pad)
                x2 = min(frame.shape[1], x2 + pad)
                y2 = min(frame.shape[0], y2 + pad)

                result["bbox"]         = [int(x1), int(y1), int(x2), int(y2)]
                result["cropped_image"]= frame[y1:y2, x1:x2].copy()
                result["crop_area"]    = float(max(0, x2 - x1) * max(0, y2 - y1))
                result["confidence"]   = best_conf
                result["method"]       = "yolo"

        # ── OpenCV contour fallback ────────────────────────
        if result["cropped_image"] is None:
            roi = _contour_detect(frame)
            if roi is not None:
                result["cropped_image"] = roi
                result["method"]        = "opencv-contour"
                result["crop_area"]     = float(roi.shape[0] * roi.shape[1])

        # ── Safe ROI selection (numpy-safe None check) ─────
        roi_for_ocr = (
            result["cropped_image"]
            if result["cropped_image"] is not None
            else frame
        )

        # ── OCR ───────────────────────────────────────────
        plate_text, ocr_conf, ocr_area = _run_ocr(roi_for_ocr)
        if plate_text:
            result["plate"]      = plate_text
            result["ocr_confidence"] = ocr_conf
            result["confidence"] = max(ocr_conf, result["confidence"])
            result["ocr_area"]   = ocr_area

    except Exception as e:
        logger.error(f"[Detector] Exception: {e}")
        result["error"] = str(e)

    result["detect_duration_ms"] = round((time.perf_counter() - t_start) * 1000, 1)
    return result


def estimate_plate_area(frame: np.ndarray) -> float | None:
    if frame is None or frame.size == 0:
        return None
    try:
        h, w = frame.shape[:2]
        max_w = max(640, DETECTION_MAX_WIDTH)
        if w > max_w:
            scale = max_w / w
            frame = cv2.resize(frame, (max_w, int(h * scale)))

        roi = _contour_detect(frame)
        if roi is None or roi.size == 0:
            return None
        rh, rw = roi.shape[:2]
        return float(rh * rw)
    except Exception:
        return None


def _contour_detect(frame: np.ndarray) -> np.ndarray | None:
    """Classic OpenCV contour plate finder."""
    try:
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur  = cv2.bilateralFilter(gray, 11, 17, 17)
        edges = cv2.Canny(blur, 30, 200)
        contours, _ = cv2.findContours(edges.copy(), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:25]

        for c in contours:
            if cv2.contourArea(c) < 1200:
                continue
            peri   = cv2.arcLength(c, True)
            approx = cv2.approxPolyDP(c, 0.018 * peri, True)
            if len(approx) == 4:
                x, y, bw, bh = cv2.boundingRect(approx)
                aspect = bw / max(bh, 1)
                if 1.2 < aspect < 7.5 and bw > 80 and bh > 35:
                    warped = _four_point_transform(frame, approx.reshape(4, 2))
                    return warped if warped is not None else frame[y:y + bh, x:x + bw]

            rect = cv2.minAreaRect(c)
            rw, rh = rect[1]
            short = min(rw, rh)
            long = max(rw, rh)
            if short <= 0:
                continue
            aspect = long / short
            if 1.2 < aspect < 12 and long > 90 and short > 18:
                warped = _four_point_transform(frame, cv2.boxPoints(rect))
                if warped is not None:
                    return warped
    except Exception as e:
        logger.error(f"[Detector] Contour: {e}")
    return None


def _order_points(pts: np.ndarray) -> np.ndarray:
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]

    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def _four_point_transform(image: np.ndarray, pts: np.ndarray) -> np.ndarray | None:
    try:
        rect = _order_points(np.asarray(pts, dtype="float32"))
        tl, tr, br, bl = rect
        width_a = np.linalg.norm(br - bl)
        width_b = np.linalg.norm(tr - tl)
        height_a = np.linalg.norm(tr - br)
        height_b = np.linalg.norm(tl - bl)
        max_width = int(max(width_a, width_b))
        max_height = int(max(height_a, height_b))
        if max_width < 40 or max_height < 15:
            return None

        dst = np.array([
            [0, 0],
            [max_width - 1, 0],
            [max_width - 1, max_height - 1],
            [0, max_height - 1],
        ], dtype="float32")
        matrix = cv2.getPerspectiveTransform(rect, dst)
        warped = cv2.warpPerspective(image, matrix, (max_width, max_height))
        if warped.shape[0] > warped.shape[1]:
            warped = cv2.rotate(warped, cv2.ROTATE_90_CLOCKWISE)
        return warped
    except Exception:
        return None


def _ocr_box_area(box) -> float | None:
    try:
        xs = [float(p[0]) for p in box]
        ys = [float(p[1]) for p in box]
        return max(0.0, max(xs) - min(xs)) * max(0.0, max(ys) - min(ys))
    except Exception:
        return None


def _ocr_box_metrics(box) -> dict | None:
    try:
        xs = [float(p[0]) for p in box]
        ys = [float(p[1]) for p in box]
        x1, x2 = min(xs), max(xs)
        y1, y2 = min(ys), max(ys)
        return {
            "x": x1,
            "y": y1,
            "cx": (x1 + x2) / 2,
            "cy": (y1 + y2) / 2,
            "height": max(1.0, y2 - y1),
            "area": max(0.0, x2 - x1) * max(0.0, y2 - y1),
        }
    except Exception:
        return None


def _rank_plate_candidate(text: str, conf: float) -> tuple[str, float] | None:
    compact = re.sub(r"[^A-Z0-9]", "", text.upper())
    if not compact:
        return None

    candidates = _plate_format_candidates(compact)
    best = None
    for candidate in candidates:
        if not is_valid_plate(candidate):
            continue
        compact_candidate = re.sub(r"[^A-Z0-9]", "", candidate)
        format_bonus = 0.18 if re.fullmatch(r"([A-Z]{2}\d{1,2}[A-Z]{1,3}\d{4}|\d{2}BH\d{4}[A-Z]{2})", compact_candidate) else 0.0
        length_bonus = 0.06 if 8 <= len(compact_candidate) <= 10 else 0.0
        score = float(conf) + format_bonus + length_bonus
        if best is None or score > best[1]:
            best = (candidate, score)
    return best


def _ocr_candidates(res: list) -> list[tuple[str, float, float | None]]:
    items = []
    candidates = []
    for box, text, conf in res:
        metrics = _ocr_box_metrics(box)
        raw = re.sub(r"[^A-Z0-9]", "", str(text).upper())
        if not raw or metrics is None:
            continue
        items.append({"box": box, "text": raw, "conf": float(conf), **metrics})
        candidates.append((raw, float(conf), metrics["area"]))

    if len(items) < 2:
        return candidates

    by_line = []
    for item in sorted(items, key=lambda i: i["cy"]):
        placed = False
        for line in by_line:
            max_h = max(item["height"], line["height"])
            if abs(item["cy"] - line["cy"]) <= max_h * 0.65:
                line["items"].append(item)
                line["cy"] = sum(i["cy"] for i in line["items"]) / len(line["items"])
                line["height"] = max(i["height"] for i in line["items"])
                placed = True
                break
        if not placed:
            by_line.append({"cy": item["cy"], "height": item["height"], "items": [item]})

    line_texts = []
    line_confs = []
    line_areas = []
    for line in sorted(by_line, key=lambda line: line["cy"]):
        ordered = sorted(line["items"], key=lambda i: i["x"])
        line_texts.append("".join(i["text"] for i in ordered))
        line_confs.extend(i["conf"] for i in ordered)
        line_areas.extend(i["area"] for i in ordered)

    avg_conf = sum(line_confs) / max(len(line_confs), 1)
    candidates.append(("".join(line_texts), avg_conf, sum(line_areas)))

    left_to_right = sorted(items, key=lambda i: i["x"])
    candidates.append((
        "".join(i["text"] for i in left_to_right),
        sum(i["conf"] for i in left_to_right) / len(left_to_right),
        sum(i["area"] for i in left_to_right),
    ))

    return candidates


def _run_ocr(roi: np.ndarray) -> tuple:
    """Run EasyOCR on multiple preprocessed versions, return best match."""
    if roi is None or roi.size == 0 or _ocr_reader is None:
        return None, 0.0, None

    best_text = None
    best_conf = 0.0
    best_score = 0.0
    best_area = None

    variants = preprocess_roi(roi)
    for img_v in variants:
        try:
            res = _ocr_reader.readtext(
                img_v,
                detail=1,
                paragraph=False,
                text_threshold=0.55,
                allowlist=OCR_ALLOWLIST,
                decoder="greedy",
                batch_size=1,
            )
            if not res:
                continue
            res.sort(key=lambda r: r[2], reverse=True)
            for text, conf, area in _ocr_candidates(res):
                ranked = _rank_plate_candidate(text, conf)
                if ranked and ranked[1] > best_score:
                    best_text = ranked[0]
                    best_conf = float(conf)
                    best_score = ranked[1]
                    best_area = area
            if best_conf >= OCR_EARLY_EXIT_CONF:
                break
        except Exception:
            continue

    # Relaxed fallback: any text with conf > 0.4
    if best_text is None:
        try:
            res = _ocr_reader.readtext(
                variants[0],
                detail=1,
                paragraph=False,
                allowlist=OCR_ALLOWLIST,
                decoder="greedy",
                batch_size=1,
            )
            if res:
                res.sort(key=lambda r: r[2], reverse=True)
                box, t, c = res[0]
                cleaned = clean_plate(t)
                if len(cleaned) >= 4 and c > 0.4:
                    best_text = cleaned
                    best_conf = float(c)
                    best_area = _ocr_box_area(box)
        except Exception:
            pass

    return best_text, best_conf, best_area


def annotate_frame(
    frame: np.ndarray,
    plate: str,
    bbox: list | None,
    confidence: float,
    is_blacklisted: bool = False,
    fps: float = 0,
    duration_ms: float = 0,
) -> np.ndarray:
    """
    Draw professional detection overlay on frame copy.
    Blue border for normal, red for blacklisted.
    Includes FPS and detection time overlay.
    """
    out   = frame.copy()
    color = (60, 60, 220) if is_blacklisted else (37, 99, 235)

    if bbox and len(bbox) == 4:
        x1, y1, x2, y2 = bbox
        # Main bounding box
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)

        # Corner accents (modern look)
        clen = 12
        for (cx, cy, dx, dy) in [
            (x1,y1,1,1),(x2,y1,-1,1),(x1,y2,1,-1),(x2,y2,-1,-1)
        ]:
            cv2.line(out,(cx,cy),(cx+dx*clen,cy),color,3)
            cv2.line(out,(cx,cy),(cx,cy+dy*clen),color,3)

        label = f"{'⚠ ' if is_blacklisted else ''}{plate}  {confidence*100:.0f}%"
        fs    = 0.55
        th    = 2
        (tw, th_px), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, th)
        cv2.rectangle(out, (x1, y1-th_px-10), (x1+tw+8, y1), color, -1)
        cv2.putText(out, label, (x1+4, y1-5),
                    cv2.FONT_HERSHEY_SIMPLEX, fs, (255,255,255), th)

    # FPS / timing overlay (bottom-left)
    overlay_text = f"FPS:{fps:.0f}  Det:{duration_ms:.0f}ms  {_model_name}"
    cv2.rectangle(out, (0, out.shape[0]-24), (len(overlay_text)*8+10, out.shape[0]), (0,0,0), -1)
    cv2.putText(out, overlay_text, (5, out.shape[0]-7),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200,200,200), 1)

    return out
