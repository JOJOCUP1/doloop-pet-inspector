"""Reproducible full-video check; reports software behavior, not PET accuracy.

python -m tests.evaluate_demo --demo demo --output tests/synthetic_validation.json
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from pet_inspector.config import Config
from pet_inspector.core import Engine


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", type=Path, default=Path("demo"))
    parser.add_argument("--output", type=Path, default=Path("tests/synthetic_validation.json"))
    args = parser.parse_args()
    labels = json.loads((args.demo / "bench_labels.json").read_text(encoding="utf-8"))
    source = args.demo / labels["video_file"]
    capture = cv2.VideoCapture(str(source))
    frames = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)
    capture.release()
    if len(frames) != labels["frame_count"]:
        raise RuntimeError(f"Decoded {len(frames)} frames, expected {labels['frame_count']}")
    labelled = {item["frame"]: item["objects"] for item in labels["frames"]}
    counts = dict(decoded_frames=len(frames), clean_frames=0, clean_candidate_frames=0,
                  target_frames=0, localized_target_frames=0, lighting_frames=0,
                  lighting_fault_frames=0, lighting_candidate_frames=0)
    with tempfile.TemporaryDirectory(prefix="pet_fixture_eval_") as temp:
        cfg = Config(source=str(source), output_dir=str(Path(temp) / "runs"),
                     reference_file=str(Path(temp) / "reference.npz"),
                     roi=(0, 0, 1, 1), audible_alert=False, playback_realtime=False,
                     pre_seconds=.5, post_seconds=.2, max_event_seconds=2,
                     cooldown_seconds=.1, record_fps=15).validate()
        engine = Engine(cfg)
        engine.set_reference(frames[:cfg.calibration_frames], save=False)
        started = time.perf_counter()
        for i, frame in enumerate(frames):
            t = i / labels["fps"]
            result = engine.process_frame(frame, source_time_s=t)
            if i in labelled:
                counts["target_frames"] += 1
                target = labelled[i][0]["box_xywh"]
                cx, cy = target[0] + target[2] / 2, target[1] + target[3] / 2
                if result.confirmed and any(b["x"] <= cx < b["x"] + b["w"] and
                                            b["y"] <= cy < b["y"] + b["h"] for b in result.boxes):
                    counts["localized_target_frames"] += 1
            elif any(a <= t < b for a, b in labels["lighting_fault_intervals_s"]):
                counts["lighting_frames"] += 1
                counts["lighting_fault_frames"] += int(result.illumination_fault)
                counts["lighting_candidate_frames"] += int(result.confirmed)
            else:
                counts["clean_frames"] += 1
                counts["clean_candidate_frames"] += int(result.confirmed)
        detector_elapsed = time.perf_counter() - started
        # New Engine avoids carrying temporal state from the direct frame pass.
        capture_engine = Engine(cfg)
        capture_engine.set_reference(frames[:cfg.calibration_frames], save=False)
        summary = capture_engine.run()
        with (Path(summary["run_dir"]) / "events.csv").open(encoding="utf-8-sig", newline="") as handle:
            events = list(csv.DictReader(handle))
        with (Path(summary["run_dir"]) / "acquisition_faults.csv").open(encoding="utf-8-sig", newline="") as handle:
            faults = list(csv.DictReader(handle))
        fault_evidence_valid = bool(faults) and all(
            row["first_image"] and cv2.imread(str(Path(summary["run_dir"]) / row["first_image"])) is not None
            for row in faults)
        event_report = [{k: row[k] for k in ("event_id", "source_time_s", "clip_start_s", "clip_end_s",
                                            "close_reason", "clip_status", "pre_available_s", "post_available_s")}
                        for row in events]
    checks = {
        "all_target_frames_localized": counts["target_frames"] == counts["localized_target_frames"],
        "no_clean_frame_candidates": counts["clean_candidate_frames"] == 0,
        "lighting_detected_as_fault": counts["lighting_frames"] == counts["lighting_fault_frames"],
        "lighting_not_material_event": counts["lighting_candidate_frames"] == 0,
        "four_separated_events": len(events) == 4,
        "all_clips_decodable": all(e["clip_status"] == "ok" for e in events),
        "last_event_closed_at_eof": bool(events) and events[-1]["close_reason"] == "eof",
        "lighting_fault_frames_persisted": sum(int(row["frame_count"]) for row in faults) == counts["lighting_frames"],
        "lighting_fault_images_decodable": fault_evidence_valid,
    }
    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "Artificial software fixture only; not user footage, real PET, a recall study, or a production acceptance test",
        "user_footage_tested": False,
        "environment": {"python": platform.python_version(), "opencv": cv2.__version__,
                        "numpy": np.__version__, "platform": platform.platform()},
        "source": str(source), "counts": counts, "checks": checks,
        "all_checks_passed": all(checks.values()),
        "detector_loop_seconds": round(detector_elapsed, 4),
        "detector_loop_fps": round(len(frames) / detector_elapsed, 2),
        "timing_limit": "In-memory 640x360 synthetic frames; excludes capture/decode, recording, UI, full-width optics and hardware. Not a line-speed guarantee.",
        "events": event_report,
        "acquisition_faults": faults,
        "unmeasured": ["Real PET defect visibility", "1-5 mm detection", "Production false positives", "Camera bandwidth and exposure", "Audible output on target speakers"],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["all_checks_passed"] else 1)


if __name__ == "__main__":
    main()
