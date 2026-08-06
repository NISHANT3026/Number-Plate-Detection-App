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

# ── Optional heavy imports ────────────────────────────────
try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    logger.warning("[Detector] ultralytics not installed")

try:
    import easyocr
    EASYOCR_AVAILABLE = True
except ImportError:
    EASYOCR_AVAILABLE = False
    logger.warning("[Detector] easyocr not installed")

# ── Model paths ───────────────────────────────────────────
CUSTOM_MODEL_PATH = Path(__file__).parent / "models" / "license_plate_detector.pt"
FALLBACK_MODEL    = "yolov8n.pt"

# ── Thread-safe singleton ─────────────────────────────────
_lock        = Lock()
_yolo_model  = None
_ocr_reader  = None
_model_name  = "none"
_model_ready = False

# ── Duplicate suppression: ring buffer of recent plates ───
_recent_plates: deque = deque(maxlen=30)   # last 30 detections
_frame_counter: int   = 0


def _load_models() -> None:
    global _yolo_model, _ocr_reader, _model_name, _model_ready
    with _lock:
        if _yolo_model is None and YOLO_AVAILABLE:
            try:
                if CUSTOM_MODEL_PATH.exists():
                    _yolo_model = YOLO(str(CUSTOM_MODEL_PATH))
                    _model_name = CUSTOM_MODEL_PATH.name
                    print(f"[Detector] ✓ Custom plate model  → {_model_name}")
                else:
                    _yolo_model = YOLO(FALLBACK_MODEL)
                    _model_name = FALLBACK_MODEL
                    print(f"[Detector] ✓ Fallback model       → {_model_name}")
            except Exception as e:
                logger.error(f"[Detector] YOLO load failed: {e}")

        if _ocr_reader is None and EASYOCR_AVAILABLE:
            try:
                _ocr_reader = easyocr.Reader(["en"], gpu=False, verbose=False)
                print("[Detector] ✓ EasyOCR loaded")
                _model_ready = True
            except Exception as e:
                logger.error(f"[Detector] EasyOCR load failed: {e}")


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


def clean_plate(raw: str) -> str:
    """Normalise OCR output to valid plate format."""
    text = re.sub(r"[^A-Z0-9\s]", "", raw.upper().strip())
    text = re.sub(r"\s+", " ", text).strip()
    return text


def is_valid_plate(text: str) -> bool:
    if len(text) < 4 or len(text) > 16:
        return False
    for rx in _PLATE_PATTERNS:
        if rx.search(text):
            return True
    letters = sum(1 for c in text if c.isalpha())
    digits  = sum(1 for c in text if c.isdigit())
    return letters >= 2 and digits >= 2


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

    # Standardise height to 80px, maintain aspect
    scale = 80 / h
    roi   = cv2.resize(roi, (int(w * scale), 80), interpolation=cv2.INTER_CUBIC)
    gray  = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    versions = []

    # A. CLAHE (Contrast Limited Adaptive Histogram Equalisation)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(4, 4))
    versions.append(clahe.apply(gray))

    # B. Gaussian blur + Otsu threshold
    blur  = cv2.GaussianBlur(gray, (3, 3), 0)
    _, ot = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    versions.append(ot)

    # C. Adaptive threshold (handles shadows / partial lighting)
    adp = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY, 11, 2)
    versions.append(adp)

    # D. Sharpened original
    kernel = np.array([[0,-1,0],[-1,5,-1],[0,-1,0]])
    sharp  = cv2.filter2D(gray, -1, kernel)
    versions.append(sharp)

    # E. Bilateral filter (edge-preserving denoising)
    bilat = cv2.bilateralFilter(gray, 9, 75, 75)
    versions.append(bilat)

    return versions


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
        "bbox":             None,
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
        # Resize large frames for speed
        h, w = frame.shape[:2]
        if w > 640:
            scale = 640 / w
            frame = cv2.resize(frame, (640, int(h * scale)))
            result["full_frame"] = frame

        # ── YOLO ──────────────────────────────────────────
        if _yolo_model is not None:
            dets      = _yolo_model(frame, verbose=False, conf=0.20)[0]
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
                result["confidence"]   = best_conf
                result["method"]       = "yolo"

        # ── OpenCV contour fallback ────────────────────────
        if result["cropped_image"] is None:
            roi = _contour_detect(frame)
            if roi is not None:
                result["cropped_image"] = roi
                result["method"]        = "opencv-contour"

        # ── Safe ROI selection (numpy-safe None check) ─────
        roi_for_ocr = (
            result["cropped_image"]
            if result["cropped_image"] is not None
            else frame
        )

        # ── OCR ───────────────────────────────────────────
        plate_text, ocr_conf = _run_ocr(roi_for_ocr)
        if plate_text:
            result["plate"]      = plate_text
            result["confidence"] = max(ocr_conf, result["confidence"])

    except Exception as e:
        logger.error(f"[Detector] Exception: {e}")
        result["error"] = str(e)

    result["detect_duration_ms"] = round((time.perf_counter() - t_start) * 1000, 1)
    return result


def _contour_detect(frame: np.ndarray) -> np.ndarray | None:
    """Classic OpenCV contour plate finder."""
    try:
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur  = cv2.bilateralFilter(gray, 11, 17, 17)
        edges = cv2.Canny(blur, 30, 200)
        contours, _ = cv2.findContours(edges.copy(), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:15]

        for c in contours:
            peri   = cv2.arcLength(c, True)
            approx = cv2.approxPolyDP(c, 0.018 * peri, True)
            if len(approx) == 4:
                x, y, bw, bh = cv2.boundingRect(approx)
                aspect = bw / max(bh, 1)
                if 1.5 < aspect < 6.5 and bw > 80:
                    return frame[y:y + bh, x:x + bw]
    except Exception as e:
        logger.error(f"[Detector] Contour: {e}")
    return None


def _run_ocr(roi: np.ndarray) -> tuple:
    """Run EasyOCR on multiple preprocessed versions, return best match."""
    if roi is None or roi.size == 0 or _ocr_reader is None:
        return None, 0.0

    best_text = None
    best_conf = 0.0

    for img_v in preprocess_roi(roi):
        try:
            res = _ocr_reader.readtext(
                img_v, detail=1, paragraph=False, text_threshold=0.55
            )
            if not res:
                continue
            res.sort(key=lambda r: r[2], reverse=True)
            for (_, text, conf) in res:
                cleaned = clean_plate(text)
                if is_valid_plate(cleaned) and conf > best_conf:
                    best_text = cleaned
                    best_conf = float(conf)
        except Exception:
            continue

    # Relaxed fallback: any text with conf > 0.4
    if best_text is None:
        try:
            res = _ocr_reader.readtext(preprocess_roi(roi)[0], detail=1, paragraph=False)
            if res:
                res.sort(key=lambda r: r[2], reverse=True)
                _, t, c = res[0]
                cleaned = clean_plate(t)
                if len(cleaned) >= 4 and c > 0.4:
                    best_text = cleaned
                    best_conf = float(c)
        except Exception:
            pass

    return best_text, best_conf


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
