# ============================================================
# SmartGate AI v4 — camera_config.py
# Purpose  : Elite low-latency threaded camera engine
#
# Supports: webcam, IP Webcam, RTSP, USB cameras
# Optimised for: slow laptops, mobile hotspot, weak WiFi
# ============================================================

import os
import cv2
import time
import logging
import threading
import numpy as np
from dataclasses import dataclass
from collections import deque

logger = logging.getLogger(__name__)


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


@dataclass
class CameraSettings:
    """All tunable camera parameters in one place."""
    source:                 str | int = 0
    process_every_n_frames: int       = _env_int("CAMERA_PROCESS_EVERY_N_FRAMES", 2)
    jpeg_quality:           int       = _env_int("CAMERA_JPEG_QUALITY", 70)
    reconnect_delay:        float     = 3.0
    max_reconnect_retries:  int       = 5
    target_width:           int       = _env_int("CAMERA_WIDTH", 1280)
    target_height:          int       = _env_int("CAMERA_HEIGHT", 720)
    fps_cap:                int       = _env_int("CAMERA_FPS_CAP", 30)


class CameraStream:
    """
    Non-blocking camera reader.

    Design:
    • Background thread reads frames continuously
    • Only the LATEST frame is stored (no queue buildup)
    • Old frames are silently discarded
    • FPS is calculated from actual frame rate

    Supports:
    • Local USB webcam (index 0, 1, 2…)
    • Android IP Webcam (http://IP:8080/video)
    • RTSP streams (rtsp://…)
    • Any OpenCV-compatible source
    """

    def __init__(self, settings: CameraSettings):
        self.settings     = settings
        self._cap         = None
        self._frame       = None
        self._lock        = threading.Lock()
        self._running     = False
        self._thread      = None
        self._frame_count = 0
        self._error: str | None = None

        # FPS tracking
        self._fps_timestamps: deque = deque(maxlen=30)
        self._fps: float = 0.0

        # Health metrics
        self.total_frames_read  = 0
        self.total_reconnects   = 0

    # ── Public API ────────────────────────────────────────

    def start(self) -> None:
        self._running = True
        self._error   = None
        self._thread  = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()
        logger.info(f"[Camera] Started — source={self.settings.source}")

    def stop(self) -> None:
        self._running = False
        if self._thread:
            self._thread.join(timeout=4)
        if self._cap and self._cap.isOpened():
            self._cap.release()
        logger.info("[Camera] Stopped")

    def get_frame(self) -> np.ndarray | None:
        with self._lock:
            return self._frame.copy() if self._frame is not None else None

    def should_process(self) -> bool:
        """True every Nth frame — throttles AI detection CPU usage."""
        self._frame_count += 1
        return (self._frame_count % self.settings.process_every_n_frames) == 0

    def is_running(self) -> bool:
        return (self._running
                and self._cap is not None
                and self._cap.isOpened())

    def get_fps(self) -> float:
        return round(self._fps, 1)

    def get_error(self) -> str | None:
        return self._error

    def get_health(self) -> dict:
        """Return camera health metrics for the status dashboard."""
        return {
            "running":       self.is_running(),
            "fps":           self.get_fps(),
            "error":         self._error,
            "source":        str(self.settings.source),
            "width":         self.settings.target_width,
            "height":        self.settings.target_height,
            "total_frames":  self.total_frames_read,
            "reconnects":    self.total_reconnects,
            "frame_count":   self._frame_count,
        }

    # ── Internals ─────────────────────────────────────────

    def _open_camera(self) -> bool:
        if self._cap:
            self._cap.release()

        src       = self.settings.source
        self._cap = cv2.VideoCapture(src)

        if not self._cap.isOpened():
            self._error = f"Cannot open: {src}"
            logger.error(f"[Camera] {self._error}")
            return False

        # Force target resolution
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH,  self.settings.target_width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.settings.target_height)
        self._cap.set(cv2.CAP_PROP_FPS,          self.settings.fps_cap)

        # MJPEG codec — essential for IP cameras (dramatically reduces latency)
        self._cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))

        # Buffer = 1 — always get the freshest frame, not stale buffered ones
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        logger.info(f"[Camera] Opened: {src}")
        self._error = None
        return True

    def _open_with_retry(self, retries: int | None = None) -> bool:
        n = retries or self.settings.max_reconnect_retries
        for attempt in range(n):
            if self._open_camera():
                return True
            wait = self.settings.reconnect_delay * (attempt + 1)
            logger.info(f"[Camera] Retry {attempt+1}/{n} in {wait:.0f}s…")
            time.sleep(wait)
        return False

    def _update_fps(self):
        now = time.monotonic()
        self._fps_timestamps.append(now)
        if len(self._fps_timestamps) >= 2:
            elapsed = self._fps_timestamps[-1] - self._fps_timestamps[0]
            if elapsed > 0:
                self._fps = (len(self._fps_timestamps) - 1) / elapsed

    def _capture_loop(self) -> None:
        if not self._open_with_retry():
            self._running = False
            self._error   = "Camera open failed after retries"
            return

        while self._running:
            ret, frame = self._cap.read()

            if not ret:
                logger.warning("[Camera] Frame read failed — reconnecting…")
                self._error = "Stream lost — reconnecting…"
                self.total_reconnects += 1
                time.sleep(self.settings.reconnect_delay)
                if not self._open_with_retry(retries=3):
                    self._running = False
                    self._error   = "Stream lost. Please restart camera."
                    break
                continue

            # Enforce target resolution (in case stream ignores our request)
            fh, fw = frame.shape[:2]
            if fw != self.settings.target_width or fh != self.settings.target_height:
                frame = cv2.resize(
                    frame,
                    (self.settings.target_width, self.settings.target_height),
                    interpolation=cv2.INTER_LINEAR,
                )

            with self._lock:
                self._frame = frame

            self.total_frames_read += 1
            self._update_fps()
            self._error = None


# ── Utility functions ─────────────────────────────────────

def build_ip_cam_url(ip: str, port: int = 8080) -> str:
    """Build MJPEG URL for Android IP Webcam app."""
    return f"http://{ip.strip()}:{port}/video"


def frame_to_jpeg(frame: np.ndarray, quality: int = 60) -> bytes | None:
    if frame is None:
        return None
    params   = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
    ret, buf = cv2.imencode(".jpg", frame, params)
    return buf.tobytes() if ret else None


def mjpeg_generator(cam: CameraStream, quality: int = 60):
    """
    Flask generator for browser-compatible MJPEG stream.
    Rate-limited to ~25 fps to protect slow clients.
    """
    frame_interval = 1.0 / cam.settings.fps_cap

    while True:
        frame = cam.get_frame()
        if frame is None:
            time.sleep(0.05)
            continue

        jpg = frame_to_jpeg(frame, quality=quality)
        if jpg:
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n"
                + jpg
                + b"\r\n"
            )

        time.sleep(frame_interval)
