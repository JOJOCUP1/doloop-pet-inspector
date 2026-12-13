"""Validated, portable JSON configuration. All image thresholds use source pixels."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path


@dataclass
class Config:
    source: str | int = 0
    output_dir: str = "runs"
    reference_file: str = "calibration/reference.npz"
    roi: tuple[float, float, float, float] = (0.05, 0.10, 0.90, 0.80)
    exclusion_rois: list[tuple[float, float, float, float]] = field(default_factory=list)
    calibration_frames: int = 21
    threshold: float = 18.0
    noise_sigma: float = 6.0
    local_sigma: float = 7.0
    local_threshold: float = 12.0
    detection_mode: str = "combined"
    min_area_px: int = 5
    max_area_fraction: float = 0.15
    max_foreground_fraction: float = 0.30
    illumination_shift_limit: float = 30.0
    saturation_fraction_limit: float = 0.15
    confirm_frames: int = 1
    mm_per_px_x: float | None = None
    mm_per_px_y: float | None = None
    web_speed_m_min: float | None = None
    exposure_us: float | None = None
    pre_seconds: float = 2.0
    post_seconds: float = 2.0
    max_event_seconds: float = 8.0
    cooldown_seconds: float = 2.0
    record_max_width: int = 1280
    record_fps: float = 15.0
    buffer_max_mb: float = 64.0
    jpeg_quality: int = 90
    playback_realtime: bool = True
    camera_width: int = 1280
    camera_height: int = 720
    camera_fps: float = 30.0
    camera_backend: str = "auto"
    camera_fourcc: str = "MJPG"
    camera_warmup_frames: int = 15
    spatial_min_brightness: float = 5.0
    spatial_max_brightness: float = 250.0
    timezone: str = "Asia/Tbilisi"
    audible_alert: bool = True
    max_frames: int = 0

    def validate(self) -> "Config":
        if isinstance(self.source, bool) or not isinstance(self.source, (str, int)):
            raise ValueError("source must be a local file path or an integer camera index")
        if isinstance(self.source, int) and self.source < 0:
            raise ValueError("camera index must be >= 0")
        if isinstance(self.source, str) and (not self.source.strip() or "://" in self.source):
            raise ValueError("Only a local file or local camera is supported; URLs are disabled")
        if len(self.roi) != 4 or any(not math.isfinite(float(v)) for v in self.roi):
            raise ValueError("roi must be four finite normalized values x,y,width,height")
        x, y, w, h = map(float, self.roi)
        if x < 0 or y < 0 or w <= 0 or h <= 0 or x + w > 1.000001 or y + h > 1.000001:
            raise ValueError("roi must fit inside normalized image coordinates 0..1")
        self.roi = (x, y, w, h)
        for rect in self.exclusion_rois:
            if len(rect) != 4 or any(not math.isfinite(float(v)) for v in rect):
                raise ValueError("Each exclusion_roi must contain finite normalized x,y,w,h")
            a, b, c, d = map(float, rect)
            if a < 0 or b < 0 or c <= 0 or d <= 0 or a + c > 1.000001 or b + d > 1.000001:
                raise ValueError("Each exclusion_roi must fit inside image coordinates 0..1")
        self.exclusion_rois = [tuple(map(float, rect)) for rect in self.exclusion_rois]
        positive = ("threshold", "local_threshold", "noise_sigma", "local_sigma",
                    "illumination_shift_limit", "record_fps", "buffer_max_mb", "camera_fps")
        for name in positive:
            val = getattr(self, name)
            if not isinstance(val, (int, float)) or not math.isfinite(val) or val <= 0:
                raise ValueError(f"{name} must be a positive finite number")
        for name in ("pre_seconds", "post_seconds", "max_event_seconds", "cooldown_seconds"):
            val = getattr(self, name)
            if not isinstance(val, (int, float)) or not math.isfinite(val) or val < 0:
                raise ValueError(f"{name} must be finite and >= 0")
        if self.max_event_seconds < self.post_seconds or self.max_event_seconds <= 0:
            raise ValueError("max_event_seconds must be positive and >= post_seconds")
        for name in ("max_area_fraction", "max_foreground_fraction", "saturation_fraction_limit"):
            val = getattr(self, name)
            if not isinstance(val, (int, float)) or not 0 < val <= 1:
                raise ValueError(f"{name} must be in (0,1]")
        for name in ("calibration_frames", "min_area_px", "confirm_frames", "camera_width", "camera_height"):
            val = getattr(self, name)
            if isinstance(val, bool) or not isinstance(val, int) or val < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.calibration_frames < 3 or self.calibration_frames > 101:
            raise ValueError("calibration_frames must be between 3 and 101")
        for name in ("camera_warmup_frames", "max_frames", "record_max_width"):
            val = getattr(self, name)
            if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                raise ValueError(f"{name} must be an integer >= 0")
        if self.record_max_width and self.record_max_width < 16:
            raise ValueError("record_max_width must be 0 (native) or >= 16")
        for name in ("mm_per_px_x", "mm_per_px_y", "web_speed_m_min", "exposure_us"):
            val = getattr(self, name)
            if val is not None and (not isinstance(val, (int, float)) or not math.isfinite(val) or val <= 0):
                raise ValueError(f"{name} must be null or a positive finite number")
        if self.detection_mode not in ("reference", "local", "combined", "spatial"):
            raise ValueError("detection_mode must be reference, local, combined, or spatial")
        if self.camera_backend not in ("auto", "dshow", "msmf"):
            raise ValueError("camera_backend must be auto, dshow, or msmf")
        if self.camera_fourcc and (len(self.camera_fourcc) != 4 or not self.camera_fourcc.isascii()):
            raise ValueError("camera_fourcc must be empty or a four-character ASCII codec request")
        if not 0 <= self.spatial_min_brightness < self.spatial_max_brightness <= 255:
            raise ValueError("spatial brightness bounds must satisfy 0 <= min < max <= 255")
        if not isinstance(self.jpeg_quality, int) or not 30 <= self.jpeg_quality <= 100:
            raise ValueError("jpeg_quality must be an integer between 30 and 100")
        if not self.output_dir or not self.reference_file or not self.timezone:
            raise ValueError("output_dir, reference_file, and timezone must be nonempty")
        return self

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "Config":
        names = {f.name for f in fields(cls)}
        unknown = set(data) - names
        if unknown:
            raise ValueError(f"Unknown configuration keys: {', '.join(sorted(unknown))}")
        return cls(**data).validate()

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def save(self, path: str | Path) -> None:
        self.validate()
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(target.suffix + ".tmp")
        temporary.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        temporary.replace(target)
