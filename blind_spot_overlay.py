"""Display ESP32-CAM footage with a calibrated blind-spot overlay."""

from __future__ import annotations

import argparse
import fcntl
import io
import json
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
from urllib.parse import urlencode

import cv2
import numpy as np


CAMERA_HOST = "10.28.135.120"
STREAM_URL = f"http://{CAMERA_HOST}:81/stream"
CAPTURE_URL = f"http://{CAMERA_HOST}/capture"
CALIBRATION_FILE = Path(__file__).with_name("calibration.json")
GROUND_CONFIG_FILE = Path(__file__).with_name("ground_config.json")

# Default is a perspective-shaped image-space zone, not a measured real-world area.
# Order: far-left, far-right, near-right, near-left.
DEFAULT_POINTS = (
    (0.30, 0.46),
    (0.70, 0.46),
    (0.98, 0.98),
    (0.02, 0.98),
)

WINDOW_NAME = "Heavy Vehicle - Virtual Blind Spot"
STREAM_PROBE_TIMEOUT_SECONDS = 4
CAPTURE_INTERVAL_SECONDS = 0.08
STREAM_RETRY_DELAY_SECONDS = 5.0
INSTANCE_LOCK_FILE = Path(__file__).with_suffix(".lock")
GROUND_PROCESS_WIDTH = 320


@dataclass
class GroundConfig:
    method: str = "lab_adaptive"
    processing_width: int = GROUND_PROCESS_WIDTH
    roi: tuple[tuple[float, float], ...] = (
        (0.02, 0.38), (0.98, 0.38), (0.98, 0.99), (0.02, 0.99)
    )
    lab_tolerance: tuple[int, int, int] = (22, 18, 24)
    max_saturation: int = 210
    min_value: int = 25
    min_region_area_ratio: float = 0.08
    confidence_threshold: float = 0.38
    morphology_kernel: int = 7
    smoothing: float = 0.72
    boundary_margin_ratio: float = 0.04
    failure_limit: int = 12
    show_mask: bool = True
    reference_lab: Optional[tuple[float, float, float]] = None


def _normalized_points(value: object) -> tuple[tuple[float, float], ...]:
    if not isinstance(value, list) or len(value) != 4:
        raise ValueError("expected four normalized points")
    points = tuple((float(item[0]), float(item[1])) for item in value)
    if any(not (0 <= x <= 1 and 0 <= y <= 1) for x, y in points):
        raise ValueError("points must be normalized")
    return points


def load_ground_config() -> GroundConfig:
    config = GroundConfig()
    if not GROUND_CONFIG_FILE.exists():
        return config
    try:
        data = json.loads(GROUND_CONFIG_FILE.read_text(encoding="utf-8"))
        config.roi = _normalized_points(data["roi"])
        config.method = str(data.get("method", config.method))
        config.processing_width = max(160, int(data.get("processing_width", config.processing_width)))
        config.lab_tolerance = tuple(int(v) for v in data.get("lab_tolerance", config.lab_tolerance))
        config.max_saturation = int(data.get("max_saturation", config.max_saturation))
        config.min_value = int(data.get("min_value", config.min_value))
        config.min_region_area_ratio = float(data.get("min_region_area_ratio", config.min_region_area_ratio))
        config.confidence_threshold = float(data.get("confidence_threshold", config.confidence_threshold))
        config.morphology_kernel = max(3, int(data.get("morphology_kernel", config.morphology_kernel)) | 1)
        config.smoothing = float(data.get("smoothing", config.smoothing))
        config.boundary_margin_ratio = float(data.get("boundary_margin_ratio", config.boundary_margin_ratio))
        config.failure_limit = max(1, int(data.get("failure_limit", config.failure_limit)))
        config.show_mask = bool(data.get("show_mask", config.show_mask))
        reference = data.get("reference_lab")
        if reference is not None:
            config.reference_lab = tuple(float(v) for v in reference)
        return config
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        print(f"Ignoring invalid {GROUND_CONFIG_FILE.name}: {error}")
        return config


def save_ground_config(config: GroundConfig) -> None:
    data = {
        "method": config.method,
        "processing_width": config.processing_width,
        "roi": [[round(x, 6), round(y, 6)] for x, y in config.roi],
        "lab_tolerance": list(config.lab_tolerance),
        "max_saturation": config.max_saturation,
        "min_value": config.min_value,
        "min_region_area_ratio": config.min_region_area_ratio,
        "confidence_threshold": config.confidence_threshold,
        "morphology_kernel": config.morphology_kernel,
        "smoothing": config.smoothing,
        "boundary_margin_ratio": config.boundary_margin_ratio,
        "failure_limit": config.failure_limit,
        "show_mask": config.show_mask,
        "reference_lab": list(config.reference_lab) if config.reference_lab else None,
    }
    GROUND_CONFIG_FILE.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"Ground configuration saved to {GROUND_CONFIG_FILE}")


def apply_xclk(xclk_mhz: int) -> bool:
    """Apply XCLK through the endpoint used by the camera settings page."""
    if xclk_mhz <= 0:
        raise ValueError("XCLK must be a positive integer in MHz")
    url = f"http://{CAMERA_HOST}/xclk?{urlencode({'xclk': xclk_mhz})}"
    try:
        with urllib.request.urlopen(url, timeout=5) as response:
            if response.status != 200:
                print(f"XCLK request failed with HTTP {response.status}")
                return False
            response.read()
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError) as error:
        print(f"XCLK request failed: {error}")
        return False
    print(f"Camera XCLK request accepted: {xclk_mhz} MHz")
    return True


def read_capture_frame() -> Optional[np.ndarray]:
    """Fetch and decode one JPEG from the camera still-capture endpoint."""
    try:
        with urllib.request.urlopen(CAPTURE_URL, timeout=3) as response:
            data = response.read()
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        print(f"Capture request failed: {error}")
        return None
    frame = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        print("Capture endpoint returned data that is not a valid JPEG.")
    return frame


def stream_responds(report_error: bool = True) -> bool:
    """Bound the stream check before opening OpenCV's blocking reader."""
    try:
        with urllib.request.urlopen(
            STREAM_URL, timeout=STREAM_PROBE_TIMEOUT_SECONDS
        ) as response:
            content_type = response.headers.get("Content-Type", "")
            response.read(1)
            if "multipart" not in content_type.lower():
                if report_error:
                    print(f"Stream returned unexpected content type: {content_type}")
                return False
            return True
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        if report_error:
            print(f"Stream probe failed: {error}")
        return False


class SingleInstance:
    """Prevent two copies of this application from opening the camera."""

    def __init__(self) -> None:
        self._file = INSTANCE_LOCK_FILE.open("w")

    def acquire(self) -> bool:
        try:
            fcntl.flock(self._file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        self._file.write(str(time.time()))
        self._file.flush()
        return True

    def close(self) -> None:
        fcntl.flock(self._file.fileno(), fcntl.LOCK_UN)
        self._file.close()


class FrameSnapshot:
    def __init__(self, frame: np.ndarray, received_at: float, sequence: int) -> None:
        self.frame = frame
        self.received_at = received_at
        self.sequence = sequence


class LatestFrameReader:
    """Capture frames off the UI thread and retain only the newest frame."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._snapshot: Optional[FrameSnapshot] = None
        self._running = True
        self._source = "unknown"
        self._capture_count = 0
        self._capture_failures = 0
        self._sequence = 0
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()

    @property
    def source(self) -> str:
        return self._source

    @property
    def running(self) -> bool:
        return self._running

    @property
    def capture_count(self) -> int:
        return self._capture_count

    @property
    def capture_failures(self) -> int:
        return self._capture_failures

    def latest(self) -> Optional[FrameSnapshot]:
        with self._lock:
            if self._snapshot is None:
                return None
            return FrameSnapshot(
                self._snapshot.frame.copy(),
                self._snapshot.received_at,
                self._snapshot.sequence,
            )

    def stop(self) -> None:
        self._running = False
        self._thread.join(timeout=4)

    def _publish(self, frame: np.ndarray) -> None:
        with self._lock:
            self._capture_count += 1
            self._sequence += 1
            self._snapshot = FrameSnapshot(frame, time.monotonic(), self._sequence)

    def _open_stream(self) -> Optional[object]:
        try:
            response = urllib.request.urlopen(STREAM_URL, timeout=STREAM_PROBE_TIMEOUT_SECONDS)
            content_type = response.headers.get("Content-Type", "").lower()
            if "multipart" not in content_type:
                response.close()
                return None
            return response
        except (urllib.error.URLError, TimeoutError, OSError):
            return None

    def _read_stream(self, response: object) -> Optional[np.ndarray]:
        buffer = bytearray()
        while self._running:
            chunk = response.read(8192)
            if not chunk:
                return None
            buffer.extend(chunk)
            start = buffer.find(b"\xff\xd8")
            end = buffer.find(b"\xff\xd9", start + 2)
            if start < 0 or end < 0:
                if len(buffer) > 1_000_000:
                    del buffer[:-65536]
                continue
            jpeg = bytes(buffer[start:end + 2])
            del buffer[:end + 2]
            frame = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
            if frame is not None:
                return frame
        return None

    def _capture_loop(self) -> None:
        stream_available = stream_responds()
        camera = self._open_stream() if stream_available else None
        using_stream = camera is not None
        self._source = STREAM_URL if using_stream else CAPTURE_URL
        print(f"Camera connection: {'connected' if using_stream else 'fallback'} ({self._source})")
        print("Capture workers started: 1")

        last_reconnect = time.monotonic()
        while self._running:
            if using_stream and camera is not None:
                try:
                    frame = self._read_stream(camera)
                except (TimeoutError, OSError, urllib.error.URLError):
                    frame = None
                if frame is not None:
                    self._publish(frame)
                    continue
                self._capture_failures += 1
                print("Stream frame read failed; reconnecting with the same capture worker.")
                camera.release()
                camera = None
                using_stream = False
                self._source = CAPTURE_URL
                last_reconnect = time.monotonic()

            now = time.monotonic()
            if now - last_reconnect >= STREAM_RETRY_DELAY_SECONDS:
                last_reconnect = now
                camera = self._open_stream() if stream_responds(False) else None
                if camera is not None:
                    using_stream = True
                    self._source = STREAM_URL
                    print("Camera stream reconnected using the existing capture worker.")
                    continue

            if not using_stream:
                frame = read_capture_frame()
                if frame is not None:
                    self._publish(frame)
                else:
                    self._capture_failures += 1
                time.sleep(CAPTURE_INTERVAL_SECONDS)
            else:
                time.sleep(0.005)

        if camera is not None:
            camera.release()


def load_calibration() -> tuple[tuple[float, float], ...]:
    if not CALIBRATION_FILE.exists():
        return DEFAULT_POINTS
    try:
        data = json.loads(CALIBRATION_FILE.read_text(encoding="utf-8"))
        values = data["points"]
        if len(values) != 4:
            raise ValueError("calibration must contain four points")
        points = tuple((float(x), float(y)) for x, y in values)
        if any(not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0) for x, y in points):
            raise ValueError("calibration coordinates must be normalized")
        return points
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        print(f"Ignoring invalid {CALIBRATION_FILE.name}: {error}")
        return DEFAULT_POINTS


def save_calibration(points: tuple[tuple[float, float], ...]) -> None:
    payload = {
        "description": "Normalized image points: far-left, far-right, near-right, near-left",
        "points": [[round(x, 6), round(y, 6)] for x, y in points],
    }
    CALIBRATION_FILE.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Calibration saved to {CALIBRATION_FILE}")


def valid_boundary(points: tuple[tuple[float, float], ...]) -> bool:
    if len(points) != 4:
        return False
    def cross(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> float:
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    def crosses(a: tuple[float, float], b: tuple[float, float],
                c: tuple[float, float], d: tuple[float, float]) -> bool:
        return cross(a, b, c) * cross(a, b, d) < 0 and cross(c, d, a) * cross(c, d, b) < 0
    if crosses(points[0], points[1], points[2], points[3]):
        return False
    turns = [cross(points[i], points[(i + 1) % 4], points[(i + 2) % 4]) for i in range(4)]
    return all(turn > 1e-9 for turn in turns) or all(turn < -1e-9 for turn in turns)


def points_for_frame(
    frame: np.ndarray, normalized: tuple[tuple[float, float], ...]
) -> np.ndarray:
    height, width = frame.shape[:2]
    return np.array(
        [(round(x * (width - 1)), round(y * (height - 1))) for x, y in normalized],
        dtype=np.int32,
    )


@dataclass
class GroundEstimate:
    mask: np.ndarray
    polygon: Optional[np.ndarray]
    confidence: float
    status: str


class GroundDetector:
    """Small, explainable ground estimator for a side-facing camera."""

    def __init__(self, config: GroundConfig, manual_points: tuple[tuple[float, float], ...]) -> None:
        self.config = config
        self.manual_points = manual_points
        self._reference_lab = (
            np.array(config.reference_lab, dtype=np.float32)
            if config.reference_lab is not None else None
        )
        self._smoothed_polygon: Optional[np.ndarray] = None
        self._failures = 0

    def calibrate_color(self, frame: np.ndarray) -> bool:
        """Use pixels inside the configured ROI to establish a Lab reference."""
        small, scale = self._resize(frame)
        roi = self._roi_mask(small)
        lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
        samples = lab[roi > 0]
        if samples.shape[0] < 100:
            return False
        self._reference_lab = np.median(samples, axis=0).astype(np.float32)
        self.config.reference_lab = tuple(float(value) for value in self._reference_lab)
        return True

    def estimate(self, frame: np.ndarray) -> GroundEstimate:
        small, scale = self._resize(frame)
        roi = self._roi_mask(small)
        mask = self._segment(small, roi)
        mask = self._clean(mask)
        polygon, confidence = self._polygon_from_mask(mask, roi, scale, frame.shape[:2])
        if polygon is None or confidence < self.config.confidence_threshold:
            self._failures += 1
            status = "LOW CONFIDENCE"
            if self._failures >= self.config.failure_limit:
                self._smoothed_polygon = None
                polygon = points_for_frame(frame, self.manual_points)
                status = "MANUAL"
            elif self._smoothed_polygon is not None:
                polygon = np.rint(self._smoothed_polygon).astype(np.int32)
            return GroundEstimate(self._full_size_mask(mask, frame.shape[:2], scale), polygon, confidence, status)

        self._failures = 0
        if self._smoothed_polygon is None:
            self._smoothed_polygon = polygon.astype(np.float32)
        else:
            alpha = float(np.clip(self.config.smoothing, 0.0, 0.95))
            self._smoothed_polygon = (
                alpha * self._smoothed_polygon + (1 - alpha) * polygon
            )
        return GroundEstimate(
            self._full_size_mask(mask, frame.shape[:2], scale),
            np.rint(self._smoothed_polygon).astype(np.int32),
            confidence,
            "AUTO GROUND",
        )

    def _resize(self, frame: np.ndarray) -> tuple[np.ndarray, float]:
        height, width = frame.shape[:2]
        if width <= self.config.processing_width:
            return frame, 1.0
        scale = self.config.processing_width / width
        return cv2.resize(frame, (self.config.processing_width, round(height * scale))), scale

    def _roi_mask(self, frame: np.ndarray) -> np.ndarray:
        points = points_for_frame(frame, self.config.roi)
        mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        cv2.fillPoly(mask, [points], 255)
        return mask

    def _segment(self, frame: np.ndarray, roi: np.ndarray) -> np.ndarray:
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).astype(np.float32)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        if self._reference_lab is None:
            roi_pixels = lab[roi > 0]
            reference = np.median(roi_pixels, axis=0) if roi_pixels.size else np.array([128, 128, 128])
        else:
            reference = self._reference_lab
        tolerance = np.array(self.config.lab_tolerance, dtype=np.float32)
        color_match = np.all(np.abs(lab - reference) <= tolerance, axis=2)
        brightness_match = hsv[:, :, 2] >= self.config.min_value
        saturation_match = hsv[:, :, 1] <= self.config.max_saturation
        return ((color_match & brightness_match & saturation_match).astype(np.uint8) * 255) & roi

    def _clean(self, mask: np.ndarray) -> np.ndarray:
        size = self.config.morphology_kernel
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        cleaned = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(cleaned, 8)
        if count <= 1:
            return np.zeros_like(mask)
        minimum = self.config.min_region_area_ratio * mask.size
        result = np.zeros_like(mask)
        for index in range(1, count):
            if stats[index, cv2.CC_STAT_AREA] >= minimum:
                result[labels == index] = 255
        return result

    def _polygon_from_mask(
        self, mask: np.ndarray, roi: np.ndarray, scale: float, shape: tuple[int, int]
    ) -> tuple[Optional[np.ndarray], float]:
        ys, xs = np.where(mask > 0)
        if len(xs) == 0:
            return None, 0.0
        top = int(np.percentile(ys, 20))
        bottom = int(np.percentile(ys, 98))
        if bottom - top < max(10, mask.shape[0] // 10):
            return None, 0.0
        rows = np.arange(top, bottom + 1)
        lefts = []
        rights = []
        for row in rows:
            columns = np.where(mask[row] > 0)[0]
            if len(columns):
                lefts.append(columns[0])
                rights.append(columns[-1])
        if len(lefts) < max(5, len(rows) // 5):
            return None, 0.0
        margin = max(1, round(mask.shape[1] * self.config.boundary_margin_ratio))
        small_points = np.array([
            (max(0, int(np.percentile(lefts, 35)) + margin), top),
            (min(mask.shape[1] - 1, int(np.percentile(rights, 65)) - margin), top),
            (min(mask.shape[1] - 1, int(np.percentile(rights, 90)) - margin), bottom),
            (max(0, int(np.percentile(lefts, 10)) + margin), bottom),
        ], dtype=np.float32)
        full_points = np.rint(small_points / scale).astype(np.int32)
        height, width = shape
        full_points[:, 0] = np.clip(full_points[:, 0], 0, width - 1)
        full_points[:, 1] = np.clip(full_points[:, 1], 0, height - 1)
        roi_area = max(1, int(np.count_nonzero(roi)))
        area_ratio = len(xs) / roi_area
        vertical_coverage = (bottom - top) / max(1, mask.shape[0])
        width_coverage = (np.median(np.array(rights) - np.array(lefts)) / max(1, mask.shape[1]))
        confidence = float(np.clip(0.45 * min(area_ratio / 0.45, 1.0)
                                   + 0.35 * min(vertical_coverage / 0.45, 1.0)
                                   + 0.20 * min(width_coverage / 0.45, 1.0), 0.0, 1.0))
        return full_points, confidence

    @staticmethod
    def _full_size_mask(mask: np.ndarray, shape: tuple[int, int], scale: float) -> np.ndarray:
        height, width = shape
        return cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)


def draw_overlay(
    frame: np.ndarray,
    points: np.ndarray,
    ground_mask: Optional[np.ndarray],
    ground_status: str,
    ground_confidence: float,
    capture_fps: float,
    processing_fps: float,
    display_fps: float,
    processing_ms: float,
    frame_age_ms: float,
) -> np.ndarray:
    points = np.asarray(points, dtype=np.int32)
    if points.shape != (4, 2):
        raise ValueError(f"blind-spot polygon must have shape (4, 2), got {points.shape}")
    overlay = frame.copy()
    if ground_mask is not None:
        green = np.zeros_like(frame)
        green[:, :, 1] = 255
        ground_pixels = ground_mask > 0
        if ground_pixels.shape != frame.shape[:2]:
            raise ValueError("ground mask dimensions must match the video frame")
        overlay[ground_pixels] = np.clip(
            frame[ground_pixels].astype(np.float32) * 0.65
            + green[ground_pixels].astype(np.float32) * 0.35,
            0,
            255,
        ).astype(np.uint8)
    overlay = cv2.addWeighted(overlay, 0.80, frame, 0.20, 0)
    cv2.fillPoly(overlay, [points], (0, 0, 255))
    result = cv2.addWeighted(overlay, 0.28, frame, 0.72, 0)
    cv2.polylines(result, [points], True, (0, 0, 255), 2, cv2.LINE_AA)
    x, y = points[0]
    cv2.putText(result, "VIRTUAL BLIND SPOT", (x, max(24, y - 10)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2, cv2.LINE_AA)
    diagnostics = (
        f"Cap {capture_fps:.1f} | Proc {processing_fps:.1f} | "
        f"Disp {display_fps:.1f} FPS | {processing_ms:.1f} ms | "
        f"Age {frame_age_ms:.0f} ms"
    )
    cv2.putText(result, f"{ground_status} {ground_confidence:.2f}", (10, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (0, 255, 255) if ground_status != "AUTO GROUND" else (0, 255, 0),
                1, cv2.LINE_AA)
    cv2.putText(result, diagnostics, (10, 42),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 0), 1, cv2.LINE_AA)
    return result


def calibrate(frame: np.ndarray) -> Optional[tuple[tuple[float, float], ...]]:
    """Calibrate on a frozen frame; accept with Enter/Y or redo with R."""
    selected: list[tuple[int, int]] = []
    labels = ("far-left", "far-right", "near-right", "near-left")
    preview = frame.copy()

    def on_mouse(event: int, x: int, y: int, _flags: int, _data: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN and len(selected) < 4:
            selected.append((x, y))

    cv2.setMouseCallback(WINDOW_NAME, on_mouse)
    print("Calibration uses a frozen frame. Click far-left, far-right, near-right, near-left.")
    while True:
        preview = frame.copy()
        for index, point in enumerate(selected):
            cv2.circle(preview, point, 5, (0, 0, 255), -1)
            cv2.putText(preview, labels[index], (point[0] + 6, point[1] - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1, cv2.LINE_AA)
        if len(selected) >= 2:
            cv2.polylines(preview, [np.array(selected)], False, (0, 0, 255), 2)
        if len(selected) == 4:
            cv2.polylines(preview, [np.array(selected)], True, (0, 0, 255), 2)
            cv2.putText(preview, "Enter/Y: save   R: redo   Q/Esc: cancel", (10, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
        else:
            cv2.putText(preview, f"Click {labels[len(selected)]}", (10, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.imshow(WINDOW_NAME, preview)
        key = cv2.waitKey(30) & 0xFF
        if key in (ord("q"), 27):
            return None
        if key == ord("r"):
            selected.clear()
        if len(selected) == 4 and key in (ord("y"), 10, 13):
            height, width = frame.shape[:2]
            result = tuple((x / (width - 1), y / (height - 1)) for x, y in selected)
            if valid_boundary(result):
                return result
            print("Boundary is invalid or self-intersecting; press R and choose points again.")


def modify_boundary(
    frame: np.ndarray,
    current: tuple[tuple[float, float], ...],
) -> Optional[tuple[tuple[float, float], ...]]:
    """Choose four replacement corners on a frozen frame and confirm the polygon."""
    selected: list[tuple[int, int]] = []
    labels = ("top-left", "top-right", "bottom-right", "bottom-left")

    def on_mouse(event: int, x: int, y: int, _flags: int, _data: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN and len(selected) < 4:
            selected.append((x, y))

    cv2.setMouseCallback(WINDOW_NAME, on_mouse)
    while True:
        preview = frame.copy()
        current_pixels = points_for_frame(frame, current)
        cv2.polylines(preview, [current_pixels], True, (80, 80, 80), 1, cv2.LINE_AA)
        for index, point in enumerate(selected):
            cv2.circle(preview, point, 7, (0, 0, 255), -1)
            cv2.putText(preview, labels[index], (point[0] + 8, point[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1, cv2.LINE_AA)
        if len(selected) >= 2:
            cv2.polylines(preview, [np.array(selected)], len(selected) == 4, (0, 0, 255), 2)
        instruction = (
            "Enter/Y: save   R: redo   Esc/Q: cancel"
            if len(selected) == 4 else f"Click {labels[len(selected)]}"
        )
        cv2.putText(preview, f"MODIFY BOUNDARY - {instruction}", (10, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.imshow(WINDOW_NAME, preview)
        key = cv2.waitKey(30) & 0xFF
        if key in (ord("q"), 27):
            return None
        if key == ord("r"):
            selected.clear()
        if len(selected) == 4 and key in (ord("y"), 10, 13):
            height, width = frame.shape[:2]
            result = tuple((x / (width - 1), y / (height - 1)) for x, y in selected)
            if valid_boundary(result):
                return result
            print("Boundary is invalid or self-intersecting; press R and choose points again.")


def calibrate_ground(frame: np.ndarray, config: GroundConfig) -> bool:
    """Select a four-point road ROI and learn its representative Lab color."""
    selected: list[tuple[int, int]] = []
    labels = ("far-left", "far-right", "near-right", "near-left")

    def on_mouse(event: int, x: int, y: int, _flags: int, _data: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN and len(selected) < 4:
            selected.append((x, y))

    cv2.setMouseCallback(WINDOW_NAME, on_mouse)
    print("Ground calibration: click a region containing visible road/ground.")
    while True:
        preview = frame.copy()
        for index, point in enumerate(selected):
            cv2.circle(preview, point, 5, (255, 255, 0), -1)
            cv2.putText(preview, labels[index], (point[0] + 6, point[1] - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1, cv2.LINE_AA)
        if len(selected) >= 2:
            cv2.polylines(preview, [np.array(selected)], len(selected) == 4, (255, 255, 0), 2)
        instruction = (
            "Enter/Y: save ROI   R: redo   Q/Esc: cancel"
            if len(selected) == 4 else f"Click {labels[len(selected)]}"
        )
        cv2.putText(preview, instruction, (10, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.imshow(WINDOW_NAME, preview)
        key = cv2.waitKey(30) & 0xFF
        if key in (ord("q"), 27):
            return False
        if key == ord("r"):
            selected.clear()
        if len(selected) == 4 and key in (ord("y"), 10, 13):
            height, width = frame.shape[:2]
            config.roi = tuple((x / (width - 1), y / (height - 1)) for x, y in selected)
            detector = GroundDetector(config, DEFAULT_POINTS)
            if not detector.calibrate_color(frame):
                print("Ground calibration failed: the selected ROI has too few pixels.")
                return False
            save_ground_config(config)
            return True


def run(
    calibrate_on_start: bool,
    reset: bool,
    xclk_mhz: Optional[int],
    ground_calibrate_on_start: bool,
    manual_only: bool,
) -> None:
    if reset and CALIBRATION_FILE.exists():
        CALIBRATION_FILE.unlink()
        print(f"Removed {CALIBRATION_FILE}")
    if xclk_mhz is not None:
        apply_xclk(xclk_mhz)
    normalized = load_calibration()
    ground_config = load_ground_config()
    if reset:
        ground_config = GroundConfig()
        save_ground_config(ground_config)
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_AUTOSIZE)
    print("Display loops started: 1")
    reader = LatestFrameReader()
    detector = GroundDetector(ground_config, normalized)
    automatic_ground = not manual_only
    last_snapshot: Optional[FrameSnapshot] = None
    last_sequence = 0
    display_count = 0
    process_count = 0
    last_metrics = time.monotonic()
    capture_count_at_metrics = 0
    display_count_at_metrics = 0
    process_count_at_metrics = 0
    capture_fps = processing_fps = display_fps = 0.0
    display_frame: Optional[np.ndarray] = None
    modify_requested = False

    def on_window_mouse(event: int, x: int, y: int, _flags: int, _data: object) -> None:
        nonlocal modify_requested
        if event == cv2.EVENT_LBUTTONDOWN and display_frame is not None:
            height, width = display_frame.shape[:2]
            if width - 200 <= x <= width - 10 and 6 <= y <= 38:
                modify_requested = True

    cv2.setMouseCallback(WINDOW_NAME, on_window_mouse)

    try:
        while last_snapshot is None and reader.running:
            last_snapshot = reader.latest()
            if last_snapshot is None:
                time.sleep(0.02)
        if last_snapshot is None:
            print("Camera unavailable. Check that the Mac is on the camera's Wi-Fi network.")
            return
        if calibrate_on_start:
            selected = calibrate(last_snapshot.frame.copy())
            if selected is not None:
                normalized = selected
                save_calibration(normalized)
                detector.manual_points = normalized
        if ground_calibrate_on_start:
            calibrate_ground(last_snapshot.frame.copy(), ground_config)
            detector = GroundDetector(ground_config, normalized)

        while True:
            snapshot = reader.latest()
            now = time.monotonic()
            if snapshot is not None and snapshot.sequence != last_sequence:
                last_snapshot = snapshot
                last_sequence = snapshot.sequence
                process_started = time.perf_counter()
                points = points_for_frame(snapshot.frame, normalized)
                estimate = (
                    detector.estimate(snapshot.frame)
                    if automatic_ground else GroundEstimate(
                        np.zeros(snapshot.frame.shape[:2], dtype=np.uint8),
                        points, 0.0, "MANUAL",
                    )
                )
                process_ms = (time.perf_counter() - process_started) * 1000
                process_count += 1
                display_count += 1
                frame_age_ms = (time.monotonic() - snapshot.received_at) * 1000
                display_frame = draw_overlay(
                    snapshot.frame,
                    estimate.polygon if estimate.polygon is not None else points,
                    estimate.mask if ground_config.show_mask and automatic_ground else None,
                    estimate.status,
                    estimate.confidence,
                    capture_fps, processing_fps,
                    display_fps, process_ms, frame_age_ms,
                )
            if now - last_metrics >= 1.0:
                elapsed = now - last_metrics
                capture_fps = (reader.capture_count - capture_count_at_metrics) / elapsed
                processing_fps = (process_count - process_count_at_metrics) / elapsed
                display_fps = (display_count - display_count_at_metrics) / elapsed
                capture_count_at_metrics = reader.capture_count
                process_count_at_metrics = process_count
                display_count_at_metrics = display_count
                last_metrics = now
            if display_frame is not None:
                height, width = display_frame.shape[:2]
                cv2.rectangle(display_frame, (width - 200, 6), (width - 10, 38), (40, 40, 40), -1)
                cv2.rectangle(display_frame, (width - 200, 6), (width - 10, 38), (255, 255, 0), 1)
                cv2.putText(
                    display_frame, "MODIFY BOUNDARY", (width - 190, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 0), 1, cv2.LINE_AA,
                )
                cv2.putText(
                    display_frame,
                    "B: Modify Boundary | C: legacy calibration | R: reset",
                    (10, max(58, display_frame.shape[0] - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    (255, 255, 0),
                    1,
                    cv2.LINE_AA,
                )
                cv2.imshow(WINDOW_NAME, display_frame)
            key = cv2.waitKey(1) & 0xFF
            if modify_requested:
                modify_requested = False
                selected = modify_boundary(last_snapshot.frame.copy(), normalized)
                cv2.setMouseCallback(WINDOW_NAME, on_window_mouse)
                if selected is not None:
                    normalized = selected
                    save_calibration(normalized)
                    detector.manual_points = normalized
                    automatic_ground = False
                    print("Boundary modified and saved in MANUAL mode. Press B or click MODIFY BOUNDARY again.")
            if key in (ord("q"), 27):
                break
            if key == ord("c"):
                selected = calibrate(last_snapshot.frame.copy())
                if selected is not None:
                    normalized = selected
                    save_calibration(normalized)
                    detector.manual_points = normalized
            if key == ord("b"):
                selected = modify_boundary(last_snapshot.frame.copy(), normalized)
                if selected is not None:
                    normalized = selected
                    save_calibration(normalized)
                    detector.manual_points = normalized
                    automatic_ground = False
                    print("Boundary modified and saved in MANUAL mode. Press B or click MODIFY BOUNDARY again.")
            if key == ord("g"):
                if calibrate_ground(last_snapshot.frame.copy(), ground_config):
                    detector = GroundDetector(ground_config, normalized)
            if key == ord("a"):
                automatic_ground = not automatic_ground
                print(f"Ground mode: {'AUTO GROUND' if automatic_ground else 'MANUAL'}")
            if key == ord("m"):
                ground_config.show_mask = not ground_config.show_mask
                save_ground_config(ground_config)
            if key == ord("r"):
                normalized = DEFAULT_POINTS
                if CALIBRATION_FILE.exists():
                    CALIBRATION_FILE.unlink()
                ground_config = GroundConfig()
                save_ground_config(ground_config)
                detector = GroundDetector(ground_config, normalized)
                print("Calibration reset to the built-in perspective default.")
    finally:
        reader.stop()
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibrate", action="store_true", help="calibrate before live display")
    parser.add_argument("--reset-calibration", action="store_true",
                        help="delete saved calibration and use the default")
    parser.add_argument("--ground-calibrate", action="store_true",
                        help="select a ground ROI and learn its color on a frozen frame")
    parser.add_argument("--manual", action="store_true",
                        help="disable automatic ground detection for this run")
    parser.add_argument(
        "--xclk",
        type=int,
        metavar="MHZ",
        help="request camera XCLK through its settings endpoint before capture",
    )
    args = parser.parse_args()
    instance = SingleInstance()
    if not instance.acquire():
        print("Another blind_spot_overlay.py instance is already running.")
        instance.close()
        return
    try:
        run(
            args.calibrate,
            args.reset_calibration,
            args.xclk,
            args.ground_calibrate,
            args.manual,
        )
    finally:
        instance.close()


if __name__ == "__main__":
    main()
