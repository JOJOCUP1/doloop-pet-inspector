"""Generate an artificial contrast fixture. It does NOT model transparent PET.

Usage: python tools/make_demo.py --output demo
Only OpenCV and NumPy are needed. Labels use half-open [start, end) intervals.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def clean_frame(width: int = 640, height: int = 360) -> np.ndarray:
    """A reproducible, mildly nonuniform transmitted-light-like flat field."""
    yy, xx = np.mgrid[0:height, 0:width]
    rng = np.random.default_rng(217)
    field = 128.0 + 3 * np.sin(xx / 73.0) + 2 * np.cos(yy / 49.0)
    field += rng.normal(0, 0.4, (height, width))
    return cv2.cvtColor(np.clip(field, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def create_demo(output: str | Path, fps: int = 30) -> dict:
    """Write a 12 s MP4, a clean calibration image and explicit fixture labels."""
    if not 10 <= fps <= 120:
        raise ValueError("fps must be between 10 and 120")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    width, height, duration = 640, 360, 12.0
    base = clean_frame(width, height)
    video = output / "bench.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError("OpenCV cannot create MP4 using mp4v on this machine")
    definitions = [
        ("dark_spot", 2.5, 3.5, 160, 35, "circle", 6, 6),
        ("bright_spot", 4.0, 5.0, 320, 225, "circle", 6, 6),
        ("thin_streak", 6.0, 7.0, 470, 45, "rectangle", 3, 22),
        ("eof_dark_spot", 11.5, 12.0, 220, 35, "circle", 6, 6),
    ]
    frames_with_objects = []
    try:
        for index in range(round(duration * fps)):
            t = index / fps
            frame = base.copy()
            labels = []
            for name, start, end, x, value, shape, sx, sy in definitions:
                if start <= t < end:
                    cy = round(75 + (t - start) * 160)
                    if shape == "circle":
                        cv2.circle(frame, (x, cy), sx, (value, value, value), -1)
                        box = [x - sx, cy - sy, 2 * sx + 1, 2 * sy + 1]
                    else:
                        cv2.rectangle(frame, (x, cy), (x + sx - 1, cy + sy - 1), (value,) * 3, -1)
                        box = [x, cy, sx, sy]
                    labels.append({"id": name, "box_xywh": box})
            if 8.0 <= t < 9.0:
                frame = cv2.add(frame, np.full_like(frame, 50))
            writer.write(frame)
            if labels:
                frames_with_objects.append({"frame": index, "time_s": t, "objects": labels})
    finally:
        writer.release()
    if not cv2.imwrite(str(output / "clean.png"), base):
        raise RuntimeError("Could not write clean calibration image")
    labels = {
        "fixture_type": "synthetic software test; NOT PET footage or manufacturing evidence",
        "purpose": "Test contrast localization, fault suppression, alert capture and recording plumbing",
        "limits": "No realistic refraction, gels, scratches, vibrations, web flutter, motion blur or camera noise",
        "video_file": video.name,
        "fps": fps,
        "width": width,
        "height": height,
        "frame_count": round(duration * fps),
        "duration_s": duration,
        "physical_scale_mm_per_px": None,
        "interval_convention": "start inclusive; end exclusive",
        "clean_calibration_interval_s": [0.0, 2.0],
        "clean_intervals_s": [[0.0, 2.5], [3.5, 4.0], [5.0, 6.0], [7.0, 8.0], [9.0, 11.5]],
        "object_intervals": [
            {"id": d[0], "start_s": d[1], "end_s": d[2], "expected": "contrast candidate, not confirmed material defect"}
            for d in definitions
        ],
        "lighting_fault_intervals_s": [[8.0, 9.0]],
        "frames": frames_with_objects,
    }
    (output / "bench_labels.json").write_text(json.dumps(labels, indent=2), encoding="utf-8")
    return labels


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("demo"), help="Output directory")
    parser.add_argument("--fps", type=int, default=30)
    args = parser.parse_args()
    result = create_demo(args.output, args.fps)
    print(f"Synthetic fixture: {args.output / 'bench.mp4'} ({result['frame_count']} frames)")
    print("This is NOT evidence of PET inspection performance. Labels: bench_labels.json")


def build_demo(output_dir: str | Path) -> dict:
    """Convenience API used by the operator launcher."""
    create_demo(output_dir)
    root = Path(output_dir)
    return {"video": str(root / "bench.mp4"), "reference": str(root / "clean.png"),
            "labels": str(root / "bench_labels.json")}


if __name__ == "__main__":
    main()
