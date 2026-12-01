"""Standalone metric ground-plane boundary viewer.

Run this with the ML environment. It intentionally does not import or start
blind_spot_overlay.py.
"""

from __future__ import annotations

import fcntl
import io
import json
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
import tkinter as tk
import numpy as np
from PIL import Image, ImageDraw, ImageTk
from tkinter import messagebox, ttk
from transformers import AutoImageProcessor, SegformerForSemanticSegmentation


ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "virtual_boundary_config.json"
CALIBRATION_PATH = ROOT / "virtual_boundary_calibration.json"
BOUNDARY_PATH = ROOT / "virtual_boundary_points.json"
LOCK_PATH = ROOT / "virtual_ground_boundary.lock"
WINDOW_TITLE = "Virtual Ground Boundary"


@dataclass
class Config:
    stream_url: str
    snapshot_url: str
    sensor_zone_url: str
    zone_heartbeat_interval_s: float
    zone_debounce_frames: int
    zone_min_overlap_pixels: int
    width_m: float
    forward_distance_m: float
    depth_m: float
    inference_interval_s: float
    inference_width: int
    ground_labels: tuple[str, ...]
    excluded_labels: tuple[str, ...]
    show_ground_mask: bool
    model_id: str


@dataclass
class Calibration:
    image_points: tuple[tuple[float, float], ...]
    ground_points: tuple[tuple[float, float], ...]
    homography: tuple[tuple[float, float, float], ...]


@dataclass
class FrameSnapshot:
    image: Image.Image
    sequence: int
    received_at: float


class SensorZoneClient:
    def __init__(self, url: str, heartbeat_interval_s: float, timeout_s: float = 0.25) -> None:
        self.url = url
        self.heartbeat_interval_s = heartbeat_interval_s
        self.timeout_s = timeout_s
        self.lock = threading.Lock()
        self.desired_state = "ZONE_CLEAR"
        self.last_sent_state: Optional[str] = None
        self.last_sent_at = 0.0
        self.running = True
        self.stop_event = threading.Event()
        self.last_error = ""
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def set_state(self, state: str) -> None:
        if state not in {"ZONE_OCCUPIED", "ZONE_CLEAR"}:
            raise ValueError(f"invalid zone state: {state}")
        with self.lock:
            self.desired_state = state

    def stop(self) -> None:
        self.running = False
        self.stop_event.set()
        self.thread.join(timeout=2)

    def _loop(self) -> None:
        while self.running:
            now = time.monotonic()
            with self.lock:
                state = self.desired_state
                due = (
                    state != self.last_sent_state
                    or now - self.last_sent_at >= self.heartbeat_interval_s
                )
            if due:
                request = urllib.request.Request(
                    self.url,
                    data=state.encode("ascii"),
                    headers={"Content-Type": "text/plain", "Connection": "close"},
                    method="POST",
                )
                try:
                    with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                        if response.status != 200:
                            raise OSError(f"HTTP {response.status}")
                    with self.lock:
                        self.last_sent_state = state
                        self.last_sent_at = time.monotonic()
                        self.last_error = ""
                except (urllib.error.URLError, TimeoutError, OSError) as error:
                    error_text = str(error)
                    if error_text != self.last_error:
                        print(f"Sensor zone unavailable: {error_text}")
                        self.last_error = error_text
            self.stop_event.wait(0.05)
@dataclass
class Segmentation:
    mask: Image.Image
    object_mask: Image.Image
    object_labels: tuple[str, ...]
    object_boxes: tuple[tuple[str, int, int, int, int], ...]
    confidence: float
    status: str
    labels: tuple[str, ...]
    sequence: int


def boundary_is_valid(points: tuple[tuple[float, float], ...]) -> bool:
    if len(points) != 4 or any(not (0 <= x <= 1 and 0 <= y <= 1) for x, y in points):
        return False

    def orientation(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> float:
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    def intersects(
        a: tuple[float, float], b: tuple[float, float],
        c: tuple[float, float], d: tuple[float, float],
    ) -> bool:
        ab_c = orientation(a, b, c)
        ab_d = orientation(a, b, d)
        cd_a = orientation(c, d, a)
        cd_b = orientation(c, d, b)
        return ab_c * ab_d < -1e-9 and cd_a * cd_b < -1e-9

    if intersects(points[0], points[1], points[2], points[3]):
        return False
    signs = [
        orientation(points[index], points[(index + 1) % 4], points[(index + 2) % 4])
        for index in range(4)
    ]
    return all(sign > 1e-9 for sign in signs) or all(sign < -1e-9 for sign in signs)


def load_boundary() -> Optional[tuple[tuple[float, float], ...]]:
    if not BOUNDARY_PATH.exists():
        return None
    try:
        data = json.loads(BOUNDARY_PATH.read_text(encoding="utf-8"))
        points = tuple((float(point[0]), float(point[1])) for point in data["normalized_points"])
        if not boundary_is_valid(points):
            raise ValueError("boundary points must form a simple in-frame polygon")
        return points
    except (OSError, KeyError, TypeError, ValueError, IndexError, json.JSONDecodeError) as error:
        print(f"Ignoring invalid {BOUNDARY_PATH.name}: {error}")
        return None


def save_boundary(points: tuple[tuple[float, float], ...]) -> None:
    if not boundary_is_valid(points):
        raise ValueError("boundary points must form a simple in-frame polygon")
    BOUNDARY_PATH.write_text(
        json.dumps({"normalized_points": points}, indent=2) + "\n",
        encoding="utf-8",
    )


def image_boundary_points(
    normalized: tuple[tuple[float, float], ...], size: tuple[int, int]
) -> tuple[tuple[float, float], ...]:
    width, height = size
    return tuple((x * width, y * height) for x, y in normalized)


def load_config() -> Config:
    data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    return Config(
        stream_url=str(data["stream_url"]),
        snapshot_url=str(data["snapshot_url"]),
        sensor_zone_url=str(data["sensor_zone_url"]),
        zone_heartbeat_interval_s=float(data["zone_heartbeat_interval_s"]),
        zone_debounce_frames=max(1, int(data["zone_debounce_frames"])),
        zone_min_overlap_pixels=max(1, int(data["zone_min_overlap_pixels"])),
        width_m=float(data["width_m"]),
        forward_distance_m=float(data["forward_distance_m"]),
        depth_m=float(data["depth_m"]),
        inference_interval_s=float(data["inference_interval_s"]),
        inference_width=int(data["inference_width"]),
        ground_labels=tuple(str(value).strip().lower() for value in data["ground_labels"]),
        excluded_labels=tuple(str(value).strip().lower() for value in data["excluded_labels"]),
        show_ground_mask=bool(data["show_ground_mask"]),
        model_id=str(data["model_id"]),
    )


def load_calibration() -> Optional[Calibration]:
    if not CALIBRATION_PATH.exists():
        return None
    try:
        data = json.loads(CALIBRATION_PATH.read_text(encoding="utf-8"))
        image_points = tuple(tuple(float(v) for v in point) for point in data["image_points"])
        ground_points = tuple(tuple(float(v) for v in point) for point in data["ground_points"])
        homography = tuple(tuple(float(v) for v in row) for row in data["ground_to_image"])
        if len(image_points) != 4 or len(ground_points) != 4 or len(homography) != 3:
            raise ValueError("calibration must contain four point pairs and a 3x3 homography")
        return Calibration(image_points, ground_points, homography)
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        print(f"Ignoring invalid {CALIBRATION_PATH.name}: {error}")
        return None


def save_calibration(
    image_points: tuple[tuple[float, float], ...],
    ground_points: tuple[tuple[float, float], ...],
    homography: list[list[float]],
) -> Calibration:
    data = {
        "description": "Ground plane coordinates in metres; +Y is forward from the vehicle.",
        "image_points": image_points,
        "ground_points": ground_points,
        "ground_to_image": homography,
    }
    CALIBRATION_PATH.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return Calibration(image_points, ground_points, tuple(tuple(row) for row in homography))


def solve_homography(
    image_points: tuple[tuple[float, float], ...],
    ground_points: tuple[tuple[float, float], ...],
) -> list[list[float]]:
    """Solve ground->image homography using a small NumPy-free linear system."""
    matrix: list[list[float]] = []
    values: list[float] = []
    for (x, y), (u, v) in zip(ground_points, image_points):
        matrix.extend([
            [x, y, 1, 0, 0, 0, -u * x, -u * y],
            [0, 0, 0, x, y, 1, -v * x, -v * y],
        ])
        values.extend([u, v])
    solution = gaussian_elimination(matrix, values)
    return [
        solution[0:3],
        solution[3:6],
        [solution[6], solution[7], 1.0],
    ]


def gaussian_elimination(matrix: list[list[float]], values: list[float]) -> list[float]:
    augmented = [row[:] + [value] for row, value in zip(matrix, values)]
    size = len(augmented)
    for column in range(size):
        pivot = max(range(column, size), key=lambda row: abs(augmented[row][column]))
        if abs(augmented[pivot][column]) < 1e-10:
            raise ValueError("calibration points are degenerate")
        augmented[column], augmented[pivot] = augmented[pivot], augmented[column]
        divisor = augmented[column][column]
        augmented[column] = [value / divisor for value in augmented[column]]
        for row in range(size):
            if row == column:
                continue
            factor = augmented[row][column]
            augmented[row] = [
                left - factor * right
                for left, right in zip(augmented[row], augmented[column])
            ]
    return [row[-1] for row in augmented]


def project_ground_point(
    point: tuple[float, float], homography: tuple[tuple[float, float, float], ...]
) -> tuple[float, float]:
    x, y = point
    u = homography[0][0] * x + homography[0][1] * y + homography[0][2]
    v = homography[1][0] * x + homography[1][1] * y + homography[1][2]
    w = homography[2][0] * x + homography[2][1] * y + homography[2][2]
    if abs(w) < 1e-10:
        raise ValueError("projected point is at infinity")
    return u / w, v / w


def rectangle_points(
    calibration: Calibration, width_m: float, forward_m: float, depth_m: float
) -> tuple[tuple[float, float], ...]:
    if width_m <= 0 or forward_m < 0 or depth_m <= 0:
        raise ValueError("width and depth must be positive; forward distance cannot be negative")
    half_width = width_m / 2
    ground = (
        (-half_width, forward_m),
        (half_width, forward_m),
        (half_width, forward_m + depth_m),
        (-half_width, forward_m + depth_m),
    )
    return tuple(project_ground_point(point, calibration.homography) for point in ground)


class SingleInstance:
    def __init__(self) -> None:
        self.file = LOCK_PATH.open("w")

    def acquire(self) -> bool:
        try:
            fcntl.flock(self.file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except BlockingIOError:
            return False

    def close(self) -> None:
        fcntl.flock(self.file.fileno(), fcntl.LOCK_UN)
        self.file.close()


class LatestFrameReader:
    STREAM_CONNECT_TIMEOUT_S = 1.5
    STREAM_RETRY_INTERVAL_S = 5.0
    SNAPSHOT_INTERVAL_S = 0.1

    def __init__(self, config: Config) -> None:
        self.config = config
        self.lock = threading.Lock()
        self.snapshot: Optional[FrameSnapshot] = None
        self.running = True
        self.status = "CONNECTING"
        self.sequence = 0
        self.capture_count = 0
        self.capture_times: deque[float] = deque()
        self.reconnect_count = 0
        self.last_error = ""
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def latest(self) -> Optional[FrameSnapshot]:
        with self.lock:
            if self.snapshot is None:
                return None
            return self.snapshot

    def metrics(self) -> tuple[float, float]:
        with self.lock:
            now = time.monotonic()
            while self.capture_times and now - self.capture_times[0] > 2.0:
                self.capture_times.popleft()
            age_ms = (
                (now - self.snapshot.received_at) * 1000
                if self.snapshot is not None else 0.0
            )
            if len(self.capture_times) < 2:
                return 0.0, age_ms
            elapsed = max(0.001, self.capture_times[-1] - self.capture_times[0])
            return (len(self.capture_times) - 1) / elapsed, age_ms

    def stop(self) -> None:
        self.running = False
        self.stop_event.set()
        self.thread.join(timeout=5)

    def _publish(self, image: Image.Image) -> None:
        with self.lock:
            self.sequence += 1
            self.capture_count += 1
            received_at = time.monotonic()
            self.capture_times.append(received_at)
            self.snapshot = FrameSnapshot(image, self.sequence, received_at)

    def _loop(self) -> None:
        last_error: Optional[str] = None
        next_stream_attempt = 0.0
        next_snapshot_attempt = 0.0
        while self.running:
            now = time.monotonic()
            if now < next_stream_attempt:
                if now >= next_snapshot_attempt:
                    self._read_snapshot_once()
                    next_snapshot_attempt = time.monotonic() + self.SNAPSHOT_INTERVAL_S
                self.stop_event.wait(min(0.05, max(0.0, next_snapshot_attempt - time.monotonic())))
                continue
            try:
                self.status = "CONNECTING"
                with urllib.request.urlopen(
                    self.config.stream_url, timeout=self.STREAM_CONNECT_TIMEOUT_S
                ) as response:
                    content_type = response.headers.get("Content-Type", "").lower()
                    if "multipart" not in content_type:
                        raise OSError(f"unexpected stream content type: {content_type}")
                    self.status = "CONNECTED"
                    last_error = None
                    self.last_error = ""
                    self._read_mjpeg(response)
            except (urllib.error.URLError, TimeoutError, OSError, ValueError) as error:
                self.status = "RECONNECTING"
                error_text = str(error)
                if error_text != last_error:
                    print(f"Stream unavailable: {error_text}")
                    last_error = error_text
                self.last_error = error_text
                self.reconnect_count += 1
                next_stream_attempt = time.monotonic() + self.STREAM_RETRY_INTERVAL_S
                next_snapshot_attempt = 0.0
        self.status = "DISCONNECTED"

    def _read_mjpeg(self, response: object) -> None:
        buffer = bytearray()
        while self.running:
            chunk = response.read(8192)
            if not chunk:
                raise OSError("stream ended")
            buffer.extend(chunk)
            while True:
                start = buffer.find(b"\xff\xd8")
                end = buffer.find(b"\xff\xd9", start + 2)
                if start < 0 or end < 0:
                    if len(buffer) > 2_000_000:
                        del buffer[:-65536]
                    break
                jpeg = bytes(buffer[start:end + 2])
                del buffer[:end + 2]
                try:
                    with Image.open(io.BytesIO(jpeg)) as decoded:
                        self._publish(decoded.convert("RGB"))
                except (OSError, ValueError):
                    continue

    def _read_snapshot_once(self) -> bool:
        try:
            separator = "&" if "?" in self.config.snapshot_url else "?"
            snapshot_url = f"{self.config.snapshot_url}{separator}_cb={time.monotonic_ns()}"
            request = urllib.request.Request(
                snapshot_url,
                headers={"Cache-Control": "no-cache", "Connection": "close"},
            )
            with urllib.request.urlopen(request, timeout=3) as response:
                with Image.open(io.BytesIO(response.read())) as decoded:
                    self._publish(decoded.convert("RGB"))
            self.status = "SNAPSHOT FALLBACK"
            return True
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as error:
            self.last_error = str(error)
            self.status = "DISCONNECTED"
            return False


class GroundInferenceWorker:
    def __init__(self, config: Config, reader: LatestFrameReader) -> None:
        self.config = config
        self.reader = reader
        self.lock = threading.Lock()
        self.result: Optional[Segmentation] = None
        self.running = True
        self.status = "MODEL LOADING"
        self.device_name = "unknown"
        self.inference_count = 0
        self.total_inference_seconds = 0.0
        self.inference_started = time.monotonic()
        self.inference_times: deque[float] = deque()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def latest(self) -> Optional[Segmentation]:
        with self.lock:
            return self.result

    def metrics(self) -> tuple[float, float]:
        with self.lock:
            if self.inference_count == 0:
                return 0.0, 0.0
            now = time.monotonic()
            while self.inference_times and now - self.inference_times[0] > 10.0:
                self.inference_times.popleft()
            average_inference_ms = self.total_inference_seconds / self.inference_count * 1000
            if len(self.inference_times) < 2:
                return 0.0, average_inference_ms
            elapsed = max(0.001, self.inference_times[-1] - self.inference_times[0])
            return (len(self.inference_times) - 1) / elapsed, average_inference_ms

    def stop(self) -> None:
        self.running = False
        self.thread.join(timeout=10)

    def _loop(self) -> None:
        try:
            processor = AutoImageProcessor.from_pretrained(self.config.model_id)
            model = SegformerForSemanticSegmentation.from_pretrained(self.config.model_id)
            device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
            try:
                model.to(device).eval()
                with torch.inference_mode():
                    warmup = processor(
                        images=Image.new("RGB", (self.config.inference_width, 240)),
                        return_tensors="pt",
                    )
                    warmup = {key: value.to(device) for key, value in warmup.items()}
                    model(**warmup)
            except RuntimeError as error:
                if device.type != "mps":
                    raise
                print(f"MPS inference unavailable; falling back to CPU: {error}")
                device = torch.device("cpu")
                model.to(device).eval()
            self.device_name = str(device)
            labels = {
                int(index): str(label).strip().lower()
                for index, label in model.config.id2label.items()
            }
            ground_ids = {
                index for index, label in labels.items() if label in self.config.ground_labels
            }
            excluded_ids = {
                index for index, label in labels.items() if label in self.config.excluded_labels
            }
            self.status = "MODEL READY"
            self.inference_started = time.monotonic()
        except Exception as error:
            self.status = f"MODEL ERROR: {error}"
            print(self.status)
            return

        last_sequence = 0
        last_inference = 0.0
        while self.running:
            snapshot = self.reader.latest()
            if snapshot is None or snapshot.sequence == last_sequence:
                time.sleep(0.02)
                continue
            now = time.monotonic()
            if now - last_inference < self.config.inference_interval_s:
                time.sleep(0.02)
                continue
            last_sequence = snapshot.sequence
            last_inference = now
            started = time.monotonic()
            image = snapshot.image
            scale = min(1.0, self.config.inference_width / image.width)
            if scale < 1:
                image = image.resize((self.config.inference_width, round(image.height * scale)))
            try:
                inputs = processor(images=image, return_tensors="pt")
                inputs = {key: value.to(device) for key, value in inputs.items()}
                with torch.inference_mode():
                    logits = model(**inputs).logits
                logits = torch.nn.functional.interpolate(
                    logits, size=(image.height, image.width), mode="bilinear", align_corners=False
                )
                classes = logits.argmax(dim=1)[0].cpu().numpy()
                mask_array = np.isin(classes, list(ground_ids)) & ~np.isin(classes, list(excluded_ids))
                object_array = np.isin(classes, list(excluded_ids))
                object_boxes: list[tuple[str, int, int, int, int]] = []
                x_scale = snapshot.image.width / image.width
                y_scale = snapshot.image.height / image.height
                for class_id in np.unique(classes[object_array]):
                    class_id = int(class_id)
                    if class_id not in excluded_ids:
                        continue
                    ys, xs = np.where(classes == class_id)
                    if len(xs):
                        object_boxes.append(
                            (
                                labels[class_id],
                                round(xs.min() * x_scale),
                                round(ys.min() * y_scale),
                                round(xs.max() * x_scale),
                                round(ys.max() * y_scale),
                            )
                        )
                object_boxes.sort()
                object_labels = tuple(box[0] for box in object_boxes)
                mask_image = Image.fromarray((mask_array * 255).astype("uint8")).resize(
                    snapshot.image.size, Image.Resampling.NEAREST
                )
                object_mask = Image.fromarray((object_array * 255).astype("uint8")).resize(
                    snapshot.image.size, Image.Resampling.NEAREST
                )
                confidence = float(logits.softmax(dim=1).amax(dim=1).mean().item())
                with self.lock:
                    self.result = Segmentation(
                        mask_image, object_mask, object_labels, tuple(object_boxes), confidence,
                        "ML GROUND" if ground_ids else "NO GROUND LABELS",
                        tuple(sorted(labels.values())), snapshot.sequence
                    )
                    self.inference_count += 1
                    self.total_inference_seconds += time.monotonic() - started
                    self.inference_times.append(time.monotonic())
                self.status = "INFERENCE"
            except Exception as error:
                if device.type == "mps" and isinstance(error, RuntimeError):
                    print(f"MPS inference failed; switching to CPU: {error}")
                    device = torch.device("cpu")
                    model.to(device).eval()
                    self.device_name = str(device)
                    continue
                self.status = f"INFERENCE ERROR: {error}"
                print(self.status)


class Application:
    def __init__(self, root: tk.Tk, config: Config) -> None:
        self.root = root
        self.config = config
        self.calibration = load_calibration()
        self.boundary_points = load_boundary()
        self.editing_points: Optional[list[tuple[float, float]]] = None
        self.dragging_index: Optional[int] = None
        self.boundary_load_status = (
            "Boundary: saved" if self.boundary_points is not None
            else "Boundary: none saved; click Modify Boundary"
        )
        self.reader = LatestFrameReader(config)
        self.inference = GroundInferenceWorker(config, self.reader)
        self.zone_client = SensorZoneClient(
            config.sensor_zone_url, config.zone_heartbeat_interval_s
        )
        self.latest: Optional[FrameSnapshot] = None
        self.last_segmentation: Optional[Segmentation] = None
        self.display_image: Optional[Image.Image] = None
        self.last_rendered_sequence = 0
        self.last_render_signature: Optional[tuple[object, ...]] = None
        self.cached_boundary: Optional[tuple[tuple[float, float], ...]] = None
        self.cached_boundary_signature: Optional[tuple[object, ...]] = None
        self.cached_mask: Optional[Image.Image] = None
        self.cached_mask_signature: Optional[tuple[object, ...]] = None
        self.display_count = 0
        self.display_started = time.monotonic()
        self.display_times: deque[float] = deque()
        self.last_status_update = 0.0
        self.calibration_clicks: list[tuple[float, float]] = []
        self.calibrating = False
        self.zone_state = "ZONE_CLEAR"
        self.zone_candidate: Optional[str] = None
        self.zone_candidate_count = 0
        self.last_zone_signature: Optional[tuple[object, ...]] = None
        self.show_boundary = tk.BooleanVar(value=True)
        self.show_mask = tk.BooleanVar(value=config.show_ground_mask)
        self.width = tk.StringVar(value=str(config.width_m))
        self.forward = tk.StringVar(value=str(config.forward_distance_m))
        self.depth = tk.StringVar(value=str(config.depth_m))
        self.status = tk.StringVar(value="Starting...")
        self.boundary_status = tk.StringVar(value="")
        self.zone_status = tk.StringVar(value="ZONE_CLEAR")
        self.boundary_edit_status = tk.StringVar(value=self.boundary_load_status)
        self.save_boundary_button: Optional[ttk.Button] = None
        self.cancel_boundary_button: Optional[ttk.Button] = None
        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.bind("<Return>", lambda _event: self.save_boundary_edit())
        self.root.after(16, self._update)

    def _build_ui(self) -> None:
        self.root.title(WINDOW_TITLE)
        self.root.geometry("1100x760")
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main = ttk.Frame(self.root, padding=8)
        main.grid(sticky="nsew")
        main.columnconfigure(0, weight=1)
        main.rowconfigure(0, weight=1)
        self.canvas = tk.Canvas(main, background="black", highlightthickness=0)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.canvas.bind("<Button-1>", self._canvas_click)
        self.canvas.bind("<ButtonPress-1>", self._boundary_press)
        self.canvas.bind("<B1-Motion>", self._boundary_drag)
        self.canvas.bind("<ButtonRelease-1>", self._boundary_release)
        controls = ttk.Frame(main)
        controls.grid(row=1, column=0, sticky="ew", pady=(8, 0))
        for column in range(8):
            controls.columnconfigure(column, weight=1 if column == 7 else 0)
        ttk.Button(controls, text="Modify Boundary", command=self.start_boundary_edit).grid(row=0, column=0, padx=4)
        self.save_boundary_button = ttk.Button(controls, text="Save Boundary", command=self.save_boundary_edit)
        self.save_boundary_button.grid(row=0, column=1, padx=4)
        self.cancel_boundary_button = ttk.Button(controls, text="Cancel", command=self.cancel_boundary_edit)
        self.cancel_boundary_button.grid(row=0, column=2, padx=4)
        ttk.Label(controls, text="Width (m)").grid(row=0, column=3)
        ttk.Entry(controls, textvariable=self.width, width=8).grid(row=0, column=4, padx=4)
        ttk.Label(controls, text="Forward (m)").grid(row=0, column=5)
        ttk.Entry(controls, textvariable=self.forward, width=8).grid(row=0, column=6, padx=4)
        ttk.Label(controls, text="Depth (m)").grid(row=0, column=7)
        ttk.Entry(controls, textvariable=self.depth, width=8).grid(row=0, column=8, padx=4)
        ttk.Label(controls, textvariable=self.boundary_edit_status).grid(row=1, column=0, columnspan=4, sticky="w")
        ttk.Button(controls, text="Calibrate Ground Plane", command=self.start_calibration).grid(row=1, column=4, padx=4)
        ttk.Button(controls, text="Reset Calibration", command=self.reset_calibration).grid(row=1, column=5, padx=4)
        ttk.Button(controls, text="Reset Boundary", command=self.reset_boundary).grid(row=1, column=6, padx=4)
        ttk.Checkbutton(controls, text="Show boundary", variable=self.show_boundary).grid(row=1, column=0, columnspan=2, sticky="w")
        ttk.Checkbutton(controls, text="Show ground mask", variable=self.show_mask).grid(row=1, column=2, columnspan=2, sticky="w")
        ttk.Button(controls, text="Quit", command=self.close).grid(row=1, column=7, sticky="e")
        ttk.Label(controls, textvariable=self.status).grid(row=2, column=0, columnspan=4, sticky="w")
        ttk.Label(controls, textvariable=self.boundary_status).grid(row=2, column=4, columnspan=4, sticky="e")
        ttk.Label(controls, textvariable=self.zone_status).grid(row=3, column=0, columnspan=8, sticky="w")
        self._set_edit_buttons(False)

    def _set_edit_buttons(self, editing: bool) -> None:
        state = "normal" if editing else "disabled"
        if self.save_boundary_button is not None:
            self.save_boundary_button.configure(state=state)
        if self.cancel_boundary_button is not None:
            self.cancel_boundary_button.configure(state=state)

    def _canvas_click(self, event: tk.Event) -> None:
        if self.calibrating:
            if self.latest is None or self.display_image is None:
                return
            image_x, image_y = self._canvas_to_image(event.x, event.y)
            if image_x is None:
                return
            self.calibration_clicks.append((image_x, image_y))
            if len(self.calibration_clicks) == 4:
                self.calibrating = False
                self._ask_ground_coordinates()
            return
        if self.editing_points is None or self.latest is None or self.display_image is None:
            return
        image_x, image_y = self._canvas_to_image(event.x, event.y)
        if image_x is None:
            return
        if len(self.editing_points) < 4:
            width, height = self.latest.image.size
            self.editing_points.append((
                min(1.0, max(0.0, image_x / width)),
                min(1.0, max(0.0, image_y / height)),
            ))
            self.boundary_edit_status.set(
                "Boundary: select Point "
                f"{len(self.editing_points) + 1} "
                f"({('near-left', 'near-right', 'far-right', 'far-left')[len(self.editing_points)]})"
                if len(self.editing_points) < 4
                else "Boundary: four points selected; press Enter or Save Boundary"
            )
            self.last_render_signature = None
            return

    def _boundary_press(self, event: tk.Event) -> None:
        if self.editing_points is None or len(self.editing_points) < 4:
            return
        image_x, image_y = self._canvas_to_image(event.x, event.y)
        if image_x is None or self.latest is None:
            return
        points = image_boundary_points(self.editing_points, self.latest.image.size)
        distances = [
            (point[0] - image_x) ** 2 + (point[1] - image_y) ** 2
            for point in points
        ]
        index = min(range(4), key=distances.__getitem__)
        self.dragging_index = index if distances[index] <= 20.0 ** 2 else None

    def _boundary_drag(self, event: tk.Event) -> None:
        if self.editing_points is None or self.dragging_index is None:
            return
        image_x, image_y = self._canvas_to_image(event.x, event.y)
        if image_x is None or self.latest is None:
            return
        width, height = self.latest.image.size
        candidate = list(self.editing_points)
        candidate[self.dragging_index] = (
            min(1.0, max(0.0, image_x / width)),
            min(1.0, max(0.0, image_y / height)),
        )
        candidate_points = tuple(candidate)
        if boundary_is_valid(candidate_points):
            self.editing_points = candidate
            self.boundary_edit_status.set("Boundary: editing")
            self.last_render_signature = None

    def _boundary_release(self, _event: tk.Event) -> None:
        self.dragging_index = None

    def start_boundary_edit(self) -> None:
        self.editing_points = (
            list(self.boundary_points) if self.boundary_points is not None else []
        )
        self.dragging_index = None
        if self.editing_points:
            self.boundary_edit_status.set("Boundary: editing; drag a corner")
        else:
            self.boundary_edit_status.set("Boundary: select Point 1 (near-left)")
        self._set_zone_state("ZONE_CLEAR", "boundary editing")
        self._set_edit_buttons(True)
        self.last_render_signature = None

    def save_boundary_edit(self) -> None:
        if self.editing_points is None:
            return
        points = tuple(self.editing_points)
        try:
            save_boundary(points)
        except ValueError as error:
            messagebox.showerror("Boundary error", str(error), parent=self.root)
            self.editing_points = []
            self.dragging_index = None
            self.boundary_edit_status.set(
                "Boundary: invalid polygon; select Point 1 (near-left)"
            )
            self.last_render_signature = None
            return
        self.boundary_points = points
        self.editing_points = None
        self.boundary_edit_status.set("Boundary: saved")
        self._set_edit_buttons(False)
        self.last_zone_signature = None
        self.last_render_signature = None

    def cancel_boundary_edit(self) -> None:
        self.editing_points = None
        self.dragging_index = None
        self.boundary_edit_status.set(
            "Boundary: saved" if self.boundary_points is not None
            else "Boundary: none saved; click Modify Boundary"
        )
        self._set_edit_buttons(False)
        self.last_zone_signature = None
        self.last_render_signature = None

    def reset_boundary(self) -> None:
        self.boundary_points = None
        self.editing_points = None
        if BOUNDARY_PATH.exists():
            BOUNDARY_PATH.unlink()
        self.boundary_edit_status.set("Boundary: removed; click Modify Boundary")
        self._set_edit_buttons(False)
        self.last_zone_signature = None
        self.last_render_signature = None

    def _canvas_to_image(self, x: int, y: int) -> tuple[Optional[float], Optional[float]]:
        if self.display_image is None or self.latest is None:
            return None, None
        canvas_width = self.canvas.winfo_width()
        canvas_height = self.canvas.winfo_height()
        scale = min(canvas_width / self.latest.image.width, canvas_height / self.latest.image.height)
        shown_width = self.latest.image.width * scale
        shown_height = self.latest.image.height * scale
        left = (canvas_width - shown_width) / 2
        top = (canvas_height - shown_height) / 2
        if not (left <= x <= left + shown_width and top <= y <= top + shown_height):
            return None, None
        return (x - left) / scale, (y - top) / scale

    def start_calibration(self) -> None:
        if self.latest is None:
            messagebox.showwarning("Calibration", "Wait for a camera frame first.")
            return
        self.calibration_clicks = []
        self.calibrating = True
        self.boundary_status.set("Click four known ground points: near-left, near-right, far-right, far-left.")

    def _ask_ground_coordinates(self) -> None:
        dialog = tk.Toplevel(self.root)
        dialog.title("Ground coordinates")
        dialog.transient(self.root)
        ttk.Label(dialog, text="Enter each clicked point's ground coordinates in metres.\nUse +Y forward; +X is camera-right.").grid(row=0, column=0, columnspan=3, padx=10, pady=8)
        entries: list[tuple[tk.Entry, tk.Entry]] = []
        for row, label in enumerate(("near-left", "near-right", "far-right", "far-left"), 1):
            ttk.Label(dialog, text=label).grid(row=row, column=0, padx=5)
            x_entry = ttk.Entry(dialog, width=8); x_entry.grid(row=row, column=1)
            y_entry = ttk.Entry(dialog, width=8); y_entry.grid(row=row, column=2)
            entries.append((x_entry, y_entry))
        def save() -> None:
            try:
                ground = tuple((float(x.get()), float(y.get())) for x, y in entries)
                homography = solve_homography(tuple(self.calibration_clicks), ground)
                self.calibration = save_calibration(tuple(self.calibration_clicks), ground, homography)
                dialog.destroy()
                self.boundary_status.set("CALIBRATED: metric ground-plane mapping saved")
            except (ValueError, tk.TclError) as error:
                messagebox.showerror("Calibration error", str(error), parent=dialog)
        ttk.Button(dialog, text="Save calibration", command=save).grid(row=5, column=0, columnspan=3, pady=10)

    def reset_calibration(self) -> None:
        self.calibration = None
        if CALIBRATION_PATH.exists():
            CALIBRATION_PATH.unlink()
        self.boundary_status.set("UNCALIBRATED: metric calibration reset")
        self._set_zone_state("ZONE_CLEAR", "calibration reset")

    def _set_zone_state(self, state: str, detail: str) -> None:
        if self.zone_state == state:
            return
        self.zone_state = state
        self.zone_client.set_state(state)
        label = "DANGER ZONE OCCUPIED" if state == "ZONE_OCCUPIED" else "ZONE CLEAR"
        self.zone_status.set(f"{label} ({detail})")
        print(f"Camera zone: {state} ({detail})")

    def _zone_observed(self) -> bool:
        if (
            self.last_segmentation is None
            or self.latest is None
            or self.boundary_points is None
            or self.editing_points is not None
        ):
            return False
        try:
            points = image_boundary_points(self.boundary_points, self.latest.image.size)
            boundary_mask = Image.new("1", self.latest.image.size)
            ImageDraw.Draw(boundary_mask).polygon(points, fill=1)
            object_pixels = np.asarray(self.last_segmentation.object_mask, dtype=np.uint8)
            boundary_pixels = np.asarray(boundary_mask, dtype=np.uint8)
            overlap = int(np.count_nonzero((object_pixels > 0) & (boundary_pixels > 0)))
            return overlap >= self.config.zone_min_overlap_pixels
        except (ValueError, KeyError, TypeError):
            return False

    def _update_zone_state(self) -> None:
        segmentation = self.last_segmentation
        if segmentation is None or self.latest is None:
            return
        try:
            boundary_values = (float(self.width.get()), float(self.forward.get()), float(self.depth.get()))
        except ValueError:
            boundary_values = ()
        signature = (
            segmentation.sequence,
            self.boundary_points,
            self.calibration.homography if self.calibration else None,
            boundary_values,
        )
        if signature == self.last_zone_signature:
            return
        self.last_zone_signature = signature
        observed_state = "ZONE_OCCUPIED" if self._zone_observed() else "ZONE_CLEAR"
        if observed_state == self.zone_candidate:
            self.zone_candidate_count += 1
        else:
            self.zone_candidate = observed_state
            self.zone_candidate_count = 1
        if (
            self.zone_candidate_count >= self.config.zone_debounce_frames
            and self.zone_state != observed_state
        ):
            self._set_zone_state(
                observed_state,
                ", ".join(segmentation.object_labels) or "no objects",
            )

    def _update(self) -> None:
        if not self.reader.running:
            return
        snapshot = self.reader.latest()
        if snapshot is not None:
            self.latest = snapshot
            self.last_segmentation = self.inference.latest()
            self._update_zone_state()
            render_signature = (
                snapshot.sequence,
                self.show_mask.get(),
                self.show_boundary.get(),
                tuple(self.editing_points) if self.editing_points is not None else self.boundary_points,
                self.width.get(),
                self.forward.get(),
                self.depth.get(),
                self.calibration is not None,
                len(self.calibration_clicks),
            )
            if render_signature != self.last_render_signature:
                self._render(snapshot)
                self.last_render_signature = render_signature
        capture_fps, frame_age_ms = self.reader.metrics()
        inference_fps, inference_ms = self.inference.metrics()
        now = time.monotonic()
        display_fps = (
            (len(self.display_times) - 1)
            / max(0.001, self.display_times[-1] - self.display_times[0])
            if len(self.display_times) >= 2 else 0.0
        )
        transport = "MJPEG" if self.reader.status in {"CONNECTING", "CONNECTED", "RECONNECTING"} else "SNAPSHOT"
        error_suffix = f", last error: {self.reader.last_error}" if self.reader.last_error else ""
        if now - self.last_status_update >= 0.25:
            self.last_status_update = now
            self.status.set(
                f"Camera: {self.reader.status} [{transport}] {capture_fps:.1f} FPS, "
                f"reconnects {self.reader.reconnect_count}{error_suffix} | "
                f"Display: {display_fps:.1f} FPS, frame age {frame_age_ms:.0f} ms | "
                f"ML: {self.inference.status} ({self.inference.device_name}), "
                f"{inference_fps:.1f} FPS, {inference_ms:.0f} ms"
            )
        self.root.after(16, self._update)

    def _render(self, snapshot: FrameSnapshot) -> None:
        self.display_count += 1
        now = time.monotonic()
        self.display_times.append(now)
        while self.display_times and now - self.display_times[0] > 2.0:
            self.display_times.popleft()
        image = snapshot.image.copy()
        if self.show_mask.get() and self.last_segmentation is not None:
            mask_signature = (self.last_segmentation.sequence, image.size)
            if mask_signature != self.cached_mask_signature:
                self.cached_mask = self.last_segmentation.mask.resize(
                    image.size, Image.Resampling.NEAREST
                )
                self.cached_mask_signature = mask_signature
            mask = self.cached_mask
            if mask is None:
                raise ValueError("ground mask cache is unavailable")
            green = Image.new("RGB", image.size, (0, 220, 0))
            image = Image.composite(Image.blend(image, green, 0.35), image, mask)
        if self.last_segmentation is not None:
            draw = ImageDraw.Draw(image, "RGBA")
            for label, left, top, right, bottom in self.last_segmentation.object_boxes:
                draw.rectangle((left, top, right, bottom), outline=(255, 220, 0, 255), width=2)
                draw.text((left + 2, max(0, top - 12)), label, fill=(255, 220, 0, 255))
        boundary_points = self.editing_points if self.editing_points is not None else self.boundary_points
        if self.show_boundary.get() and boundary_points:
            try:
                points = image_boundary_points(boundary_points, image.size)
                draw = ImageDraw.Draw(image, "RGBA")
                draw.polygon(points, fill=(255, 0, 0, 75), outline=(255, 0, 0, 255), width=3)
                width, height = image.size
                visible = all(0 <= x < width and 0 <= y < height for x, y in points)
                self.boundary_status.set(
                    "IMAGE BOUNDARY: visible"
                    if visible else "IMAGE BOUNDARY: partly outside image"
                )
            except (ValueError, KeyError, TypeError) as error:
                self.boundary_status.set(f"BOUNDARY ERROR: {error}")
        elif self.editing_points is not None:
            self.boundary_status.set("IMAGE BOUNDARY: editing")
        elif self.calibrating:
            self.boundary_status.set(f"Calibration: {len(self.calibration_clicks)}/4 points selected")
        else:
            self.boundary_status.set(
                "IMAGE BOUNDARY: not created" if self.boundary_points is None
                else "IMAGE BOUNDARY: hidden"
            )
        self.display_image = image
        canvas_width = max(1, self.canvas.winfo_width())
        canvas_height = max(1, self.canvas.winfo_height())
        scale = min(canvas_width / image.width, canvas_height / image.height)
        shown = image.resize((round(image.width * scale), round(image.height * scale)))
        left = (canvas_width - shown.width) // 2
        top = (canvas_height - shown.height) // 2
        self.photo = ImageTk.PhotoImage(shown)
        self.canvas.delete("all")
        self.canvas.create_image(canvas_width // 2, canvas_height // 2, image=self.photo, anchor="center")
        if self.calibrating:
            for x, y in self.calibration_clicks:
                self.canvas.create_oval(
                    left - 4 + round(x * scale),
                    top - 4 + round(y * scale),
                    left + 4 + round(x * scale),
                    top + 4 + round(y * scale),
                    fill="yellow",
                )
        if self.editing_points is not None:
            editing_pixels = image_boundary_points(tuple(self.editing_points), image.size)
            if len(editing_pixels) >= 2:
                line_points = [
                    coordinate
                    for point in editing_pixels
                    for coordinate in (
                        left + round(point[0] * scale),
                        top + round(point[1] * scale),
                    )
                ]
                self.canvas.create_line(
                    *line_points,
                    fill="yellow",
                    width=2,
                )
                if len(editing_pixels) == 4:
                    self.canvas.create_line(
                        left + round(editing_pixels[-1][0] * scale),
                        top + round(editing_pixels[-1][1] * scale),
                        left + round(editing_pixels[0][0] * scale),
                        top + round(editing_pixels[0][1] * scale),
                        fill="yellow",
                        width=2,
                    )
            point_names = ("near-left", "near-right", "far-right", "far-left")
            for index, (x, y) in enumerate(editing_pixels):
                radius = 8
                self.canvas.create_oval(
                    left + round(x * scale) - radius,
                    top + round(y * scale) - radius,
                    left + round(x * scale) + radius,
                    top + round(y * scale) + radius,
                    fill="white",
                    outline="red",
                    width=2,
                )
                self.canvas.create_text(
                    left + round(x * scale),
                    top + round(y * scale) - 14,
                    text=f"{index + 1}: {point_names[index]}",
                    fill="yellow",
                )

    def close(self) -> None:
        self.zone_client.stop()
        self.reader.stop()
        self.inference.stop()
        self.root.destroy()


def main() -> None:
    instance = SingleInstance()
    if not instance.acquire():
        print("Another virtual_ground_boundary.py instance is already running.")
        instance.close()
        return
    try:
        root = tk.Tk()
        Application(root, load_config())
        root.mainloop()
    finally:
        instance.close()


if __name__ == "__main__":
    main()
