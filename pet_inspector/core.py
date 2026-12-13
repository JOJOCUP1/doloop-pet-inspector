"""Offline, CPU-only inspection baseline and bounded evidence recorder.

Candidates are optical anomalies, never confirmed material defects. No model is
updated during inspection. Camera properties and software timing are advisory.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import shutil
import sqlite3
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Iterable
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import cv2
import numpy as np

from .config import Config


def _zone(name: str):
    try:
        return ZoneInfo(name)
    except ZoneInfoNotFoundError:
        if name == "Asia/Tbilisi":
            return timezone(timedelta(hours=4), "Asia/Tbilisi")
        raise ValueError(f"Timezone unavailable: {name}; install tzdata")


def _json_write(path: Path, data: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def _rect(rect, shape) -> tuple[int, int, int, int]:
    height, width = shape[:2]
    x, y, w, h = rect
    x0, y0 = max(0, round(x * width)), max(0, round(y * height))
    x1, y1 = min(width, round((x + w) * width)), min(height, round((y + h) * height))
    if x1 - x0 < 2 or y1 - y0 < 2:
        raise ValueError("ROI must contain at least 2 x 2 source pixels")
    return x0, y0, x1 - x0, y1 - y0


def _gray(frame: np.ndarray) -> np.ndarray:
    if frame.dtype != np.uint8 or frame.ndim not in (2, 3):
        raise ValueError("Expected an 8-bit grayscale or BGR image")
    return frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def open_capture(config: Config) -> cv2.VideoCapture:
    """Open local camera/file. Requested camera settings are checked, not assumed."""
    config.validate()
    if isinstance(config.source, str) and not Path(config.source).is_file():
        raise FileNotFoundError(f"Local source file does not exist: {config.source}")
    # DirectShow often avoids the long MSMF startup/buffering path on Windows.
    # Driver settings remain requests; neither backend proves sensor latency.
    if isinstance(config.source, int) and os.name == "nt":
        backend = cv2.CAP_MSMF if config.camera_backend == "msmf" else cv2.CAP_DSHOW
        capture = cv2.VideoCapture(config.source, backend)
        if not capture.isOpened() and config.camera_backend == "auto":
            capture.release()
            capture = cv2.VideoCapture(config.source)
    else:
        capture = cv2.VideoCapture(config.source)
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"Cannot open source: {config.source}")
    if isinstance(config.source, int):
        if config.camera_fourcc:
            capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*config.camera_fourcc))
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, config.camera_width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, config.camera_height)
        capture.set(cv2.CAP_PROP_FPS, config.camera_fps)
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return capture


@dataclass
class CapturedFrame:
    frame: np.ndarray
    sequence: int
    received_at: float
    received_epoch: float


class LatestFrameCapture:
    """One pending camera frame, replaced by newer frames while analysis is busy.

    This bounds our queue, not the camera/driver queue. Receipt timestamps are
    measured after read() returns and must not be described as sensor exposure
    timestamps. Replaced frames were NOT inspected and represent coverage gaps.
    The worker alone reads/releases VideoCapture, avoiding simultaneous reads.
    """

    def __init__(self, capture):
        self.capture = capture
        self._condition = threading.Condition()
        self._stop = threading.Event()
        self._pending = None
        self._received = 0
        self._dropped = 0
        self._failures = 0
        self._first_at = None
        self._last_at = None
        self._error = None
        self._closed = False
        self._thread = threading.Thread(target=self._capture_loop, name="camera-latest-frame", daemon=True)

    def start(self):
        self._thread.start()
        return self

    def _capture_loop(self):
        try:
            while not self._stop.is_set():
                ok, frame = self.capture.read()
                received_at, received_epoch = time.perf_counter(), time.time()
                if not ok or frame is None:
                    with self._condition:
                        self._failures += 1
                    raise RuntimeError("Camera read failed; inspection coverage has stopped")
                if self._stop.is_set():
                    break
                with self._condition:
                    self._received += 1
                    if self._pending is not None:
                        self._dropped += 1
                    self._first_at = received_at if self._first_at is None else self._first_at
                    self._last_at = received_at
                    self._pending = CapturedFrame(frame, self._received, received_at, received_epoch)
                    self._condition.notify_all()
        except Exception as exc:
            with self._condition:
                self._error = str(exc)
        finally:
            self.capture.release()
            with self._condition:
                self._closed = True
                self._condition.notify_all()

    def take(self, timeout: float = 0.25) -> CapturedFrame | None:
        with self._condition:
            self._condition.wait_for(lambda: self._pending is not None or self._closed, timeout)
            packet, self._pending = self._pending, None
            if packet is None and self._error:
                raise RuntimeError(self._error)
            return packet

    def stats(self) -> dict:
        with self._condition:
            duration = (self._last_at - self._first_at) if self._received >= 2 else 0.0
            return dict(captured_frames=self._received, dropped_frames=self._dropped,
                        camera_read_failures=self._failures, pending_frames=int(self._pending is not None),
                        capture_fps=(self._received - 1) / duration if duration > 0 else 0.0,
                        capture_closed=self._closed)

    def close(self, timeout: float = 2.0) -> bool:
        self._stop.set()
        self._thread.join(timeout)
        return not self._thread.is_alive()


@dataclass
class DetectionResult:
    boxes: list[dict]
    mask: np.ndarray
    illumination_fault: bool
    fault_reason: str
    score: float
    mean_shift: float
    foreground_fraction: float
    roi_px: tuple[int, int, int, int]
    confirmed: bool
    preview_bgr: np.ndarray


class EventRecorder:
    """JPEG ring bounded by time and bytes; constant-FPS MP4 with timing sidecar.

    The MP4 is an operator-review derivative. Full-resolution JPG is saved at the
    trigger; source timing is preserved in each event JSON, not inferred from MP4.
    """

    FIELDS = ("event_id", "timestamp", "source_time_s", "clip_start_s", "clip_end_s",
              "defect_image", "annotated_image", "clip_file", "clip_status", "close_reason",
              "frame_count", "clip_fps", "source_width", "source_height", "record_width",
              "record_height", "boxes_json", "pre_requested_s", "pre_available_s",
              "post_requested_s", "post_available_s", "trigger_count", "error")

    def __init__(self, config: Config, run_dir: Path, source_fps: float):
        self.config = config
        self.run_dir = run_dir
        self.fps = min(config.record_fps, source_fps) if source_fps > 0 else config.record_fps
        self.buffer: deque = deque()
        self.buffer_bytes = 0
        self.max_bytes = int(config.buffer_max_mb * 1024 * 1024)
        self.last_sample_s = -math.inf
        self.cooldown_until = -math.inf
        self.active: dict | None = None
        self.writer = None
        self.event_count = 0
        self.errors: list[str] = []
        self.buffer_truncated = False
        self.connection = sqlite3.connect(str(run_dir / "events.sqlite"))
        self.connection.execute("PRAGMA synchronous=FULL")
        columns = ", ".join(f'"{field}" TEXT' for field in self.FIELDS)
        self.connection.execute(f"CREATE TABLE events ({columns}, PRIMARY KEY(event_id))")
        self.connection.commit()
        self._export_csv()

    def _export_csv(self):
        path = self.run_dir / "events.csv"
        temporary = path.with_suffix(".csv.tmp")
        with temporary.open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.writer(stream)
            writer.writerow(self.FIELDS)
            writer.writerows(self.connection.execute("SELECT * FROM events ORDER BY rowid"))
        temporary.replace(path)

    def _record_image(self, frame):
        height, width = frame.shape[:2]
        scale = min(1.0, self.config.record_max_width / width) if self.config.record_max_width else 1.0
        # Most MP4 encoders require even dimensions. No resizing occurs in detection.
        target = (max(2, int(width * scale) // 2 * 2), max(2, int(height * scale) // 2 * 2))
        return frame if target == (width, height) else cv2.resize(frame, target, interpolation=cv2.INTER_AREA)

    def _write(self, frame, source_s):
        if self.active is None or self.writer is None:
            return
        try:
            self.writer.write(frame)
            self.active["frame_times_s"].append(float(source_s))
        except cv2.error as exc:
            self.active["error"] = f"MP4 write failed: {exc}"
            self.writer.release()
            self.writer = None

    def _start(self, raw, result, source_s, timestamp):
        if shutil.disk_usage(self.run_dir).free < 128 * 1024 * 1024:
            raise RuntimeError("Less than 128 MiB disk space remains; recording stopped")
        self.event_count += 1
        event_id = f"event_{self.event_count:05d}"
        image_name, annotated_name, clip_name = (f"{event_id}.jpg", f"{event_id}_marked.jpg", f"{event_id}.mp4")
        errors = []
        if not cv2.imwrite(str(self.run_dir / image_name), raw, [cv2.IMWRITE_JPEG_QUALITY, 95]):
            errors.append("Full-resolution defect JPG could not be saved")
            image_name = ""
        if not cv2.imwrite(str(self.run_dir / annotated_name), result.preview_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95]):
            errors.append("Annotated JPG could not be saved")
            annotated_name = ""
        recording = self._record_image(raw)
        height, width = recording.shape[:2]
        self.active = dict(event_id=event_id, timestamp=timestamp, source_time_s=float(source_s),
                           defect_image=image_name, annotated_image=annotated_name, clip_file=clip_name,
                           clip_status="pending", source_width=raw.shape[1], source_height=raw.shape[0],
                           record_width=width, record_height=height, clip_fps=self.fps,
                           boxes_json=json.dumps(result.boxes), pre_requested_s=self.config.pre_seconds,
                           post_requested_s=self.config.post_seconds, trigger_count=1,
                           frame_times_s=[], last_trigger_s=source_s, error="; ".join(errors))
        self.writer = cv2.VideoWriter(str(self.run_dir / clip_name), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (width, height))
        if not self.writer.isOpened():
            self.writer.release()
            self.writer = None
            self.active["error"] += "; MP4 encoder unavailable (mp4v); image/log only"
        for when, encoded in self.buffer:
            if when >= source_s - self.config.pre_seconds:
                decoded = cv2.imdecode(np.frombuffer(encoded, np.uint8), cv2.IMREAD_COLOR)
                if decoded is not None:
                    self._write(decoded, when)
        # A trigger between regular recorder samples must still be represented.
        if not self.active["frame_times_s"] or self.active["frame_times_s"][-1] < source_s - 1e-6:
            self._write(recording, source_s)
        _json_write(self.run_dir / f"{event_id}.pending.json", self.active)

    def step(self, raw, result: DetectionResult, source_s: float, timestamp: str) -> bool:
        """Return True only when a new alert group starts."""
        sampled = source_s - self.last_sample_s >= 1 / self.fps - 1e-6
        recording = None
        if sampled:
            recording = self._record_image(raw)
            ok, encoded = cv2.imencode(".jpg", recording, [cv2.IMWRITE_JPEG_QUALITY, self.config.jpeg_quality])
            if not ok:
                raise RuntimeError("Cannot encode evidence prebuffer JPEG")
            item = encoded.tobytes()
            self.buffer.append((source_s, item))
            self.buffer_bytes += len(item)
            self.last_sample_s = source_s
            while self.buffer and (self.buffer[0][0] < source_s - self.config.pre_seconds or self.buffer_bytes > self.max_bytes):
                if self.buffer_bytes > self.max_bytes:
                    self.buffer_truncated = True
                self.buffer_bytes -= len(self.buffer.popleft()[1])
        created = False
        if self.active is None and result.confirmed and source_s >= self.cooldown_until:
            self._start(raw, result, source_s, timestamp)
            created = True
        elif self.active is not None:
            if sampled:
                self._write(recording, source_s)
            if result.confirmed:
                self.active["last_trigger_s"] = source_s
                self.active["trigger_count"] += 1
            deadline = min(self.active["last_trigger_s"] + self.config.post_seconds,
                           self.active["source_time_s"] + self.config.max_event_seconds)
            if source_s >= deadline:
                self.finish("max_duration" if source_s >= self.active["source_time_s"] + self.config.max_event_seconds else "post_complete", source_s)
        return created

    def finish(self, reason: str, source_s: float):
        if self.active is None:
            return
        data = self.active
        if self.writer is not None:
            self.writer.release()
            self.writer = None
        times = data["frame_times_s"]
        data.update(clip_start_s=times[0] if times else source_s, clip_end_s=times[-1] if times else source_s,
                    frame_count=len(times), close_reason=reason,
                    pre_available_s=max(0.0, data["source_time_s"] - times[0]) if times else 0.0,
                    post_available_s=max(0.0, times[-1] - data["last_trigger_s"]) if times else 0.0)
        clip = self.run_dir / data["clip_file"]
        check = cv2.VideoCapture(str(clip)) if clip.exists() else None
        decodable = False
        if check is not None:
            decodable = bool(check.isOpened() and check.read()[0])
            check.release()
        data["clip_status"] = "ok" if decodable and not data["error"] else "error"
        if not decodable:
            data["error"] += "; MP4 missing or first frame cannot be decoded"
        if data["error"]:
            self.errors.append(f"{data['event_id']}: {data['error'].strip('; ')}")
        data["error"] = data["error"].strip("; ")
        data["timing_note"] = "MP4 uses constant declared fps; frame_times_s are authoritative. Frames may be downscaled/JPEG encoded."
        data["buffer_truncated_by_memory"] = self.buffer_truncated
        _json_write(self.run_dir / f"{data['event_id']}.json", data)
        values = [data.get(field, "") for field in self.FIELDS]
        with self.connection:
            self.connection.execute(f"INSERT INTO events VALUES ({','.join('?' for _ in self.FIELDS)})", values)
        self._export_csv()
        (self.run_dir / f"{data['event_id']}.pending.json").unlink(missing_ok=True)
        self.active = None
        self.cooldown_until = source_s + self.config.cooldown_seconds

    def close(self, reason, source_s):
        try:
            self.finish(reason, source_s)
        finally:
            if self.writer is not None:
                self.writer.release()
            self.connection.close()


class Engine:
    """Run in a UI worker thread; callback must not mutate toolkit widgets directly."""

    def __init__(self, config: Config, on_update: Callable[[dict], None] | None = None):
        self.config = config.validate()
        self.on_update = on_update
        self._lock = threading.Lock()
        self._state = dict(status="idle", message="Calibration required", frame_index=0,
                           event_count=0, fault_count=0, new_fault=False, warnings=[])
        self.reference = None
        self.noise = None
        self.metadata = None
        self.valid = None
        self.gain = None
        self._spatial_key = None
        self._consecutive = 0
        self._tz = _zone(config.timezone)

    def status(self) -> dict:
        with self._lock:
            return dict(self._state)

    def _update(self, **values):
        frame = values.pop("preview_bgr", None)
        with self._lock:
            self._state.update(values)
            snapshot = dict(self._state)
        if frame is not None:
            snapshot["preview_bgr"] = frame
        if self.on_update is not None:
            self.on_update(snapshot)

    def _setup_valid_mask(self):
        x, y, width, height = self.metadata["roi_px"]
        self.valid = np.ones((height, width), dtype=bool)
        for rect in self.config.exclusion_rois:
            a, b, c, d = _rect(rect, self.metadata["frame_shape"])
            x0, y0, x1, y1 = max(a, x) - x, max(b, y) - y, min(a + c, x + width) - x, min(b + d, y + height) - y
            if x1 > x0 and y1 > y0:
                self.valid[y0:y1, x0:x1] = False
        if self.valid.sum() < 16:
            raise ValueError("Fewer than 16 usable ROI pixels remain after exclusions")
        self._valid_count = int(self.valid.sum())

    def _setup_reference(self):
        self._spatial_key = None
        self._setup_valid_mask()
        background = cv2.GaussianBlur(self.reference, (0, 0), self.config.local_sigma)
        target = float(np.median(background[self.valid]))
        self.gain = np.clip(target / np.maximum(background, 20.0), 0.5, 4.0)

    def _setup_spatial(self, shape):
        """Geometry only. No first-frame background, median, or clean learning."""
        key = (tuple(shape), tuple(self.config.roi), tuple(map(tuple, self.config.exclusion_rois)))
        if key == self._spatial_key:
            return
        self.metadata = dict(version=1, mode="spatial", source=str(self.config.source),
                             frame_shape=list(shape), roi=list(self.config.roi),
                             roi_px=list(_rect(self.config.roi, shape)), calibration_frames=0,
                             clean_sample_confirmed_by_caller=False,
                             semantics="Per-frame local contrast; no clean reference or automatic background learning")
        self._setup_valid_mask()
        self._spatial_key = key
        self._consecutive = 0

    def set_reference(self, frames: Iterable[np.ndarray], save: bool = True) -> dict:
        """Caller explicitly certifies these frames show clean film in fixed geometry."""
        stack = []
        shape = None
        roi = None
        for frame in frames:
            gray = _gray(frame)
            if shape is None:
                shape = tuple(gray.shape)
                roi = _rect(self.config.roi, shape)
            if tuple(gray.shape) != shape:
                raise ValueError("Calibration frame dimensions changed")
            x, y, width, height = roi
            stack.append(gray[y:y + height, x:x + width].copy())
            if len(stack) * width * height > 384 * 1024 * 1024:
                raise ValueError("Calibration exceeds 384 MiB; reduce calibration_frames or ROI")
        if len(stack) < 3:
            raise ValueError("At least 3 clean frames are required for calibration")
        samples = np.stack(stack).astype(np.float32)
        self.reference = np.median(samples, axis=0).astype(np.float32)
        self.noise = (1.4826 * np.median(np.abs(samples - self.reference), axis=0)).astype(np.float32)
        self.metadata = dict(version=1, created_at=datetime.now(self._tz).isoformat(), source=str(self.config.source),
                             frame_shape=list(shape), roi=list(self.config.roi), roi_px=list(roi),
                             calibration_frames=len(stack), clean_sample_confirmed_by_caller=True)
        self._setup_reference()
        saturation = np.mean((self.reference[self.valid] <= 2) | (self.reference[self.valid] >= 253))
        if saturation > self.config.saturation_fraction_limit:
            self.reference = None
            raise ValueError("Calibration is heavily saturated; adjust light/exposure before calibration")
        self.metadata["median_noise_dn"] = float(np.median(self.noise[self.valid]))
        if save:
            target = Path(self.config.reference_file)
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_suffix(target.suffix + ".tmp")
            with temporary.open("wb") as stream:
                np.savez_compressed(stream, reference=self.reference, noise=self.noise, metadata=json.dumps(self.metadata))
            temporary.replace(target)
        self._consecutive = 0
        self._update(status="calibrated", message="Frozen clean reference saved", calibration=self.metadata)
        return dict(self.metadata)

    def load_reference(self) -> dict:
        target = Path(self.config.reference_file)
        if not target.is_file():
            raise FileNotFoundError("Calibration file missing. Calibrate explicitly on clean film first.")
        with np.load(target, allow_pickle=False) as data:
            reference, noise = data["reference"].copy(), data["noise"].copy()
            metadata = json.loads(str(data["metadata"]))
        if metadata.get("version") != 1 or not np.allclose(metadata["roi"], self.config.roi):
            raise ValueError("Calibration version/ROI mismatch; recalibrate")
        if reference.shape != noise.shape or reference.shape != tuple(metadata["roi_px"][3:1:-1]):
            raise ValueError("Invalid calibration array geometry")
        if not np.isfinite(reference).all() or not np.isfinite(noise).all():
            raise ValueError("Invalid calibration values")
        self.reference, self.noise, self.metadata = reference, noise, metadata
        self._setup_reference()
        self._consecutive = 0
        return dict(metadata)

    def calibrate(self, frame_count: int | None = None, stop_event: threading.Event | None = None) -> dict:
        """Explicit clean-sample operation; file sources restart at their first frame."""
        count = frame_count or self.config.calibration_frames
        if count < 3 or count > 101:
            raise ValueError("Calibration frame count must be 3..101")
        capture = open_capture(self.config)
        frames = []
        self._update(status="calibrating", message="Capturing caller-confirmed clean frames")
        try:
            warmup = self.config.camera_warmup_frames if isinstance(self.config.source, int) else 0
            for index in range(count + warmup):
                if stop_event and stop_event.is_set():
                    raise RuntimeError("Calibration cancelled; previous reference unchanged")
                ok, frame = capture.read()
                if not ok:
                    raise RuntimeError("Source ended before enough calibration frames were captured")
                if index >= warmup:
                    frames.append(frame)
                    if len(frames) * frame.size > 384 * 1024 * 1024:
                        raise ValueError("Calibration frames exceed 384 MiB; reduce frame count")
                    self._update(preview_bgr=frame, calibration_progress=f"{len(frames)}/{count}")
            return self.set_reference(frames)
        except Exception as exc:
            self._update(status="error", message=str(exc))
            raise
        finally:
            capture.release()

    def process_frame(self, frame: np.ndarray, source_time_s: float = 0.0) -> DetectionResult:
        spatial = self.config.detection_mode == "spatial"
        if self.reference is None and not spatial:
            raise RuntimeError("A clean frozen calibration is required")
        gray = _gray(frame)
        if spatial:
            self._setup_spatial(gray.shape)
        if list(gray.shape) != self.metadata["frame_shape"]:
            raise ValueError("Source dimensions differ from calibration; recalibrate at this resolution")
        x, y, width, height = self.metadata["roi_px"]
        current = gray[y:y + height, x:x + width].astype(np.float32)
        if spatial:
            shift = 0.0  # There is deliberately no temporal reference to compare.
            residual = current - cv2.GaussianBlur(current, (0, 0), self.config.local_sigma)
            binary = np.abs(residual) >= self.config.threshold
        else:
            difference = current - self.reference
            shift = float(np.median(difference[self.valid]))
            residual = (difference - shift) * self.gain
            threshold = np.maximum(self.config.threshold, self.config.noise_sigma * np.maximum(self.noise, 1.0) * self.gain)
            reference_mask = np.abs(residual) >= threshold
            if self.config.detection_mode == "reference":
                binary = reference_mask
            else:
                local_residual = residual - cv2.GaussianBlur(residual, (0, 0), self.config.local_sigma)
                local_mask = np.abs(local_residual) >= np.maximum(self.config.local_threshold, threshold * 0.65)
                binary = local_mask if self.config.detection_mode == "local" else reference_mask | local_mask
        binary &= self.valid
        fraction = float(binary.sum() / self._valid_count)
        saturation = float(np.mean((current[self.valid] <= 2) | (current[self.valid] >= 253)))
        faults = []
        if spatial:
            brightness = float(np.mean(current[self.valid]))
            if brightness < self.config.spatial_min_brightness or brightness > self.config.spatial_max_brightness:
                faults.append("Mean brightness outside configured spatial-mode range; review illumination/material")
        if abs(shift) > self.config.illumination_shift_limit:
            faults.append("Global brightness shift: light/exposure/motion or broad material change")
        if saturation > self.config.saturation_fraction_limit:
            faults.append("Excessive clipping/saturation")
        if fraction > self.config.max_foreground_fraction:
            faults.append("Too much changed area: scene/lighting fault or broad defect; review required")
        mask = binary.astype(np.uint8) * 255
        count, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        boxes = []
        for row in stats[1:count]:
            a, b, c, d, area = map(int, row)
            if area > self.config.max_area_fraction * self._valid_count:
                faults.append("Large connected change exceeds configured baseline range")
            if self.config.min_area_px <= area <= self.config.max_area_fraction * self._valid_count:
                boxes.append(dict(x=x + a, y=y + b, w=c, h=d, area_px=area,
                                  score=float(np.max(np.abs(residual[b:b + d, a:a + c]))),
                                  width_mm=c * self.config.mm_per_px_x if self.config.mm_per_px_x else None,
                                  height_mm=d * self.config.mm_per_px_y if self.config.mm_per_px_y else None))
        fault = bool(faults)
        if boxes and not fault:
            self._consecutive += 1
        else:
            self._consecutive = 0
        confirmed = bool(boxes) and not fault and self._consecutive >= self.config.confirm_frames
        preview = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR) if frame.ndim == 2 else frame.copy()
        color = (0, 165, 255) if fault else (30, 30, 240) if confirmed else (70, 190, 70)
        cv2.rectangle(preview, (x, y), (x + width - 1, y + height - 1), color, 2)
        for box in boxes:
            cv2.rectangle(preview, (box["x"], box["y"]), (box["x"] + box["w"], box["y"] + box["h"]), color, 2)
        label = "REVIEW: ACQUISITION / BROAD CHANGE" if fault else "ANOMALY CANDIDATE" if confirmed else "MONITORING (POC)"
        cv2.putText(preview, label, (12, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        return DetectionResult(boxes, mask, fault, "; ".join(dict.fromkeys(faults)),
                               float(np.max(np.abs(residual[self.valid]))), shift, fraction,
                               (x, y, width, height), confirmed, preview)

    def _coverage_warnings(self, source_info):
        warnings = ["Proof of concept: anomaly candidates are not verified material defects.",
                    "Driver/sensor buffering and hardware frame loss are not measurable here; frame age starts when read() returns."]
        if self.config.detection_mode == "spatial":
            warnings.append("Spatial mode has no clean calibration: ordinary texture, reflections and edges can alarm; uniform/broad defects may be missed.")
        if not self.config.mm_per_px_x or not self.config.mm_per_px_y:
            warnings.append("Physical scale is uncalibrated; 1-5 mm detectability is not established.")
        elif max(self.config.mm_per_px_x, self.config.mm_per_px_y) > 0.2:
            warnings.append("Fewer than 5 pixels per 1 mm on at least one axis; 1 mm inspection is unvalidated.")
        if not self.config.web_speed_m_min:
            warnings.append("Web speed unknown: along-web coverage and motion blur are unvalidated.")
        if self.config.web_speed_m_min and self.config.mm_per_px_y:
            roi_height_mm = self.metadata["roi_px"][3] * self.config.mm_per_px_y
            step_mm = self.config.web_speed_m_min * 1000 / 60 / max(source_info["fps"], 0.1)
            if step_mm > roi_height_mm * 0.8:
                warnings.append("Reported FPS provides less than 20% along-web overlap at the entered speed.")
            if self.config.exposure_us:
                blur = self.config.web_speed_m_min * 1000 / 60 * self.config.exposure_us / 1e6 / self.config.mm_per_px_y
                warnings.append(f"Calculated motion blur is {blur:.2f} pixels; validate with measured exposure and speed.")
        if self.config.record_max_width and source_info["width"] > self.config.record_max_width:
            warnings.append("Review clips are downscaled; trigger JPG and detection use source resolution.")
        if self.config.confirm_frames > 1:
            warnings.append("Multi-frame confirmation can miss fast defects visible for only one frame.")
        if self.metadata.get("source") != str(self.config.source):
            warnings.append("Reference came from another source. Reuse requires unchanged camera, ROI, film and lighting.")
        if source_info["is_camera"]:
            warnings.append("Camera analysis uses only the latest pending frame. Replaced frames are counted but NOT inspected; full web coverage is not guaranteed.")
            if (source_info["width"], source_info["height"]) != (self.config.camera_width, self.config.camera_height):
                warnings.append("Camera did not report the requested resolution; actual dimensions are recorded in session metadata.")
            if not source_info["fps"] or abs(source_info["fps"] - self.config.camera_fps) > 0.5:
                warnings.append("Camera did not report the requested FPS; reported/observed rates do not prove frame delivery.")
        if self.config.exposure_us:
            warnings.append("exposure_us is an operator-entered calculation value; this application does not apply or verify camera exposure.")
        return warnings

    def run(self, stop_event: threading.Event | None = None, pause_event: threading.Event | None = None) -> dict:
        stop = stop_event or threading.Event()
        pause = pause_event or threading.Event()
        if self.reference is None and self.config.detection_mode != "spatial":
            self.load_reference()
        self._consecutive = 0
        capture = open_capture(self.config)
        is_camera = isinstance(self.config.source, int)
        nominal_fps = capture.get(cv2.CAP_PROP_FPS)
        nominal_fps = float(nominal_fps) if math.isfinite(nominal_fps) and 0.1 < nominal_fps < 1000 else 0.0
        if not nominal_fps and not is_camera:
            capture.release()
            raise RuntimeError("File has no usable FPS metadata; transcode with known constant FPS before inspection")
        source_info = dict(source=str(self.config.source), is_camera=is_camera, fps=nominal_fps,
                           width=int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), height=int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                           reported_frame_count=int(max(0, capture.get(cv2.CAP_PROP_FRAME_COUNT))),
                           backend=capture.getBackendName())
        fourcc = int(capture.get(cv2.CAP_PROP_FOURCC))
        source_info["reported_fourcc"] = "".join(chr((fourcc >> (8 * offset)) & 255) for offset in range(4)).strip("\x00")
        scale_invalidated = False
        if is_camera and (self.config.mm_per_px_x or self.config.mm_per_px_y) and (source_info["width"], source_info["height"]) != (self.config.camera_width, self.config.camera_height):
            self.config.mm_per_px_x = self.config.mm_per_px_y = None
            scale_invalidated = True
        try:
            if self.config.detection_mode == "spatial":
                self._setup_spatial((source_info["height"] or self.config.camera_height,
                                     source_info["width"] or self.config.camera_width))
            run_dir = Path(self.config.output_dir) / (datetime.now(self._tz).strftime("run_%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:8])
            run_dir.mkdir(parents=True, exist_ok=False)
            warnings = self._coverage_warnings(source_info)
            if scale_invalidated:
                warnings.append("Physical scale cleared: actual camera resolution differs from the request. Measure scale again at the delivered resolution.")
            reference_path = Path(self.config.reference_file)
            reference_hash = (hashlib.sha256(reference_path.read_bytes()).hexdigest()
                              if self.config.detection_mode != "spatial" and reference_path.exists() else None)
            session = dict(started_at=datetime.now(self._tz).isoformat(), config=self.config.to_dict(),
                           source=source_info, calibration=self.metadata, reference_sha256=reference_hash,
                           timestamp_semantics="camera timestamp is read-receipt wall-clock time, not sensor exposure time; file timestamp is processing wall-clock time, not original recording time; source_time_s is media or camera read-receipt elapsed time",
                           capture_policy="one replaceable latest frame for camera; sequential complete decoding for file",
                           exposure_semantics="exposure_us is operator-entered for calculations only; camera exposure is not set or verified",
                           warnings=warnings, status="running", run_dir=str(run_dir.resolve()))
            _json_write(run_dir / "session.json", session)
        except BaseException:
            capture.release()
            raise
        recorder = None
        fault_log = None
        camera_reader = None
        index, detections, faults, source_s, previous_s = 0, 0, 0, 0.0, -1.0
        started = time.perf_counter()
        pacing_started = started
        processing_seconds = 0.0
        max_frame_age_ms = 0.0
        max_analysis_gap_ms = 0.0
        run_frame_shape = None
        last_camera_receipt = started
        delivery_stats = dict(captured_frames=0, dropped_frames=0, camera_read_failures=0,
                              pending_frames=0, capture_fps=0.0, capture_closed=False)
        reason = "stopped"
        error = None
        try:
            recorder = EventRecorder(self.config, run_dir, nominal_fps)
            fault_log = AcquisitionFaultLog(run_dir)
            if is_camera:
                camera_reader = LatestFrameCapture(capture).start()
            self._update(status="running", message="Spatial local-contrast inspection (no calibration)" if self.config.detection_mode == "spatial" else "Frozen-reference inspection",
                         warnings=warnings, source=source_info, run_dir=str(run_dir.resolve()))
            while not stop.is_set():
                if pause.is_set():
                    self._update(status="paused", message="Inspection paused; coverage is interrupted")
                    paused_at = time.perf_counter()
                    while pause.is_set() and not stop.wait(0.05):
                        pass  # Camera worker keeps replacing its single pending frame.
                    pacing_started += time.perf_counter() - paused_at
                    if "Inspection was paused; camera coverage is incomplete." not in warnings:
                        warnings.append("Inspection was paused; camera coverage is incomplete.")
                    if stop.is_set():
                        break
                packet = None
                if is_camera:
                    packet = camera_reader.take(timeout=0.25)
                    if packet is None:
                        if time.perf_counter() - last_camera_receipt > 5.0:
                            raise RuntimeError("No camera frame received for 5 seconds; camera/driver may be stalled")
                        continue
                    frame, ok = packet.frame, True
                    last_camera_receipt = packet.received_at
                else:
                    ok, frame = capture.read()
                if not ok:
                    if is_camera:
                        raise RuntimeError("Camera read failed; inspection coverage has stopped")
                    reported = source_info["reported_frame_count"]
                    if reported and index < reported - 2:
                        raise RuntimeError(f"Video ended/decoder failed early: {index}/{reported} reported frames")
                    reason = "eof"
                    break
                if is_camera:
                    source_s = packet.received_at - started
                    if previous_s >= 0:
                        max_analysis_gap_ms = max(max_analysis_gap_ms, (source_s - previous_s) * 1000)
                else:
                    reported_s = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                    derived_s = index / nominal_fps
                    source_s = reported_s if math.isfinite(reported_s) and reported_s > previous_s and abs(reported_s - derived_s) < 5 else derived_s
                previous_s = source_s
                if run_frame_shape is None:
                    run_frame_shape = frame.shape[:2]
                elif frame.shape[:2] != run_frame_shape:
                    raise RuntimeError("Frame dimensions changed during inspection; stop and verify camera geometry/physical scale")
                if is_camera and index == 0:
                    source_info["width"], source_info["height"] = frame.shape[1], frame.shape[0]
                    if (self.config.mm_per_px_x or self.config.mm_per_px_y) and (frame.shape[1], frame.shape[0]) != (self.config.camera_width, self.config.camera_height):
                        self.config.mm_per_px_x = self.config.mm_per_px_y = None
                        warnings.append("Physical scale cleared: delivered frame dimensions differ from requested camera resolution; measure scale again.")
                tick = time.perf_counter()
                result = self.process_frame(frame, source_s)
                if index == 0:
                    session["calibration"] = self.metadata
                index += 1
                detections += int(result.confirmed)
                faults += int(result.illumination_fault)
                timestamp = (datetime.fromtimestamp(packet.received_epoch, self._tz) if packet else datetime.now(self._tz)).isoformat(timespec="milliseconds")
                previous_fault_count = fault_log.count
                fault_log.step(frame, result, source_s, timestamp)
                new_fault = fault_log.count > previous_fault_count
                new_event = recorder.step(frame, result, source_s, timestamp)
                processing_seconds += time.perf_counter() - tick
                elapsed = max(time.perf_counter() - started, 1e-6)
                active_id = recorder.active["event_id"] if recorder.active else None
                current_warnings = warnings + recorder.errors[-3:]
                if recorder.buffer_truncated:
                    current_warnings += ["Pre-event buffer shortened by configured memory limit."]
                fps = index / elapsed
                frame_age_ms = (time.perf_counter() - packet.received_at) * 1000 if packet else 0.0
                max_frame_age_ms = max(max_frame_age_ms, frame_age_ms)
                if camera_reader:
                    delivery_stats = camera_reader.stats()
                    if delivery_stats["dropped_frames"]:
                        current_warnings += [f"{delivery_stats['dropped_frames']} camera frames replaced before analysis; defects in those frames can be missed."]
                if is_camera and nominal_fps and index > nominal_fps * 2 and fps < nominal_fps * 0.9:
                    current_warnings += ["Processing/capture is below reported camera FPS; coverage may be lost."]
                self._update(status="running", message=result.fault_reason or "Anomaly candidate" if result.illumination_fault or result.confirmed else "Monitoring",
                             preview_bgr=result.preview_bgr, frame_index=index, source_time_s=source_s,
                             fps=fps, processing_fps=index / max(processing_seconds, 1e-6),
                             capture_fps=delivery_stats["capture_fps"], dropped_frames=delivery_stats["dropped_frames"],
                             captured_frames=delivery_stats["captured_frames"], camera_read_failures=delivery_stats["camera_read_failures"],
                             frame_age_ms=frame_age_ms, max_analysis_gap_ms=max_analysis_gap_ms,
                             detection_count=detections, event_count=recorder.event_count, warnings=current_warnings,
                             illumination_fault=result.illumination_fault, boxes=result.boxes,
                             fault_count=fault_log.count, new_fault=new_fault,
                             score=result.score, active_event=active_id, new_event=new_event,
                             candidate=result.confirmed, source=source_info)
                if self.config.max_frames and index >= self.config.max_frames:
                    reason = "max_frames"
                    break
                if not is_camera and self.config.playback_realtime:
                    delay = pacing_started + (index / nominal_fps) - time.perf_counter()
                    if delay > 0:
                        stop.wait(delay)
        except Exception as exc:
            error = str(exc)
            reason = "error"
        finally:
            if camera_reader is not None:
                if not camera_reader.close():
                    error = f"{error + '; ' if error else ''}Camera driver has not returned from read(); camera may remain allocated until process exit"
                    reason = "error"
                delivery_stats = camera_reader.stats()
            else:
                capture.release()
            if fault_log is not None:
                try:
                    fault_log.close(source_s, datetime.now(self._tz).isoformat(timespec="milliseconds"))
                except Exception as exc:
                    error = f"{error + '; ' if error else ''}Acquisition fault log failed: {exc}"
                    reason = "error"
            if recorder is not None:
                try:
                    recorder.close(reason, source_s)
                except Exception as exc:
                    error = f"{error + '; ' if error else ''}Evidence finalization failed: {exc}"
                    reason = "error"
                warnings += recorder.errors
            if delivery_stats["dropped_frames"]:
                warnings.append(f"{delivery_stats['dropped_frames']} captured camera frames were replaced before analysis; coverage is incomplete.")
            session.update(ended_at=datetime.now(self._tz).isoformat(), status=reason, error=error,
                           config=self.config.to_dict(),
                           frame_count=index, event_count=recorder.event_count if recorder else 0,
                           candidate_frame_count=detections, acquisition_fault_frames=faults,
                           fault_interval_count=fault_log.count if fault_log else 0,
                           elapsed_s=time.perf_counter() - started, final_source_time_s=source_s,
                           processing_fps=index / max(processing_seconds, 1e-6), warnings=warnings,
                           capture_metrics=delivery_stats, dropped_frames=delivery_stats["dropped_frames"],
                           capture_fps=delivery_stats["capture_fps"], max_frame_age_ms=max_frame_age_ms,
                           max_analysis_gap_ms=max_analysis_gap_ms,
                           unprocessed_captured_frames=max(0, delivery_stats["captured_frames"] - index) if is_camera else 0)
            _json_write(run_dir / "session.json", session)
            self._update(status="error" if error else "finished", message=error or f"Inspection finished: {reason}",
                         frame_index=index, event_count=session["event_count"], warnings=warnings,
                         active_event=None, new_event=False, fault_count=session["fault_interval_count"],
                         new_fault=False, illumination_fault=False, candidate=False, summary=session)
        if error:
            raise RuntimeError(error)
        return session


class AcquisitionFaultLog:
    """Persist fault intervals, their first frame, then at most one image/second.

    Broad material changes can trigger this gate: suppressed candidate alarms
    must never mean the evidence is discarded or the material is accepted.
    """

    FIELDS = ("fault_id", "start_timestamp", "end_timestamp", "start_source_s",
              "end_source_s", "reason", "frame_count", "snapshot_count", "first_image", "image_prefix")

    def __init__(self, run_dir: Path):
        self.run_dir = run_dir
        self.stream = (run_dir / "acquisition_faults.csv").open("w", newline="", encoding="utf-8-sig")
        self.writer = csv.DictWriter(self.stream, fieldnames=self.FIELDS)
        self.writer.writeheader()
        self.stream.flush()
        self.active = None
        self.count = 0
        self.last_snapshot_s = -math.inf

    def _finish(self, source_s, timestamp):
        if self.active is not None:
            self.active.update(end_source_s=source_s, end_timestamp=timestamp)
            self.writer.writerow(self.active)
            self.stream.flush()
            self.active = None

    def step(self, frame, result, source_s, timestamp):
        if self.active is not None and (not result.illumination_fault or result.fault_reason != self.active["reason"]):
            self._finish(source_s, timestamp)
        if not result.illumination_fault:
            return
        if self.active is None:
            self.count += 1
            prefix = f"fault_{self.count:05d}"
            self.active = dict(fault_id=prefix, start_timestamp=timestamp, end_timestamp=timestamp,
                               start_source_s=source_s, end_source_s=source_s, reason=result.fault_reason,
                               frame_count=0, snapshot_count=0, first_image="", image_prefix=prefix)
        self.active["frame_count"] += 1
        if self.active["snapshot_count"] == 0 or source_s - self.last_snapshot_s >= 1.0 - 1e-6:
            filename = f"{self.active['image_prefix']}_{self.active['snapshot_count']:04d}.jpg"
            if not cv2.imwrite(str(self.run_dir / filename), frame, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                raise RuntimeError("Acquisition fault JPG could not be saved")
            if not self.active["first_image"]:
                self.active["first_image"] = filename
            self.active["snapshot_count"] += 1
            self.last_snapshot_s = source_s

    def close(self, source_s, timestamp):
        try:
            self._finish(source_s, timestamp)
        finally:
            self.stream.close()
