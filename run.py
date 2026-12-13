"""Doloop PET prototype entry point; all analysis stays local."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import sys

from pet_inspector.config import Config
from pet_inspector.core import Engine


def main():
    if getattr(sys, "frozen", False):
        os.chdir(Path(sys.executable).parent)
    parser = argparse.ArgumentParser(description="Doloop PET bench inspection (not production validated)")
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    parser.add_argument("--source", help="Local video file path; use --camera for live capture")
    parser.add_argument("--camera", type=int)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--calibrate-first", action="store_true", help="You confirm the initial calibration frames contain clean film")
    parser.add_argument("--fast", action="store_true", help="Analyze file without real-time playback pacing")
    parser.add_argument("--demo", action="store_true", help="Generate synthetic software fixture, not real PET footage")
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--self-check", action="store_true", help="Check bundled GUI imports without opening a camera")
    args = parser.parse_args()
    if args.self_check:
        import tkinter as tk
        import cv2
        import numpy as np
        from pet_inspector.ui import OperatorUI
        root = tk.Tk()
        root.withdraw()
        OperatorUI(root, Config(), Path("config.json"))
        root.update_idletasks()
        root.destroy()
        print(json.dumps({"gui_initialized": True, "camera_opened": False,
                          "opencv": cv2.__version__, "numpy": np.__version__,
                          "frozen_executable": bool(getattr(sys, "frozen", False))}))
        return 0
    cfg = Config.load(args.config) if args.config.exists() else Config()
    if args.demo:
        from tools.make_demo import create_demo
        create_demo("demo")
        cfg.source = str(Path("demo/bench.mp4").resolve())
        cfg.reference_file = "demo/reference.npz"
        cfg.output_dir = "runs/demo"
        cfg.roi = (0., 0., 1., 1.)
        cfg.detection_mode = "combined"
        cfg.audible_alert = False
    if args.source is not None:
        cfg.source = args.source
    if args.camera is not None:
        cfg.source = args.camera
    if args.fast:
        cfg.playback_realtime = False
    if args.max_frames is not None:
        cfg.max_frames = args.max_frames
    cfg.validate()
    if not args.headless:
        if args.calibrate_first:
            parser.error("--calibrate-first is for --headless; use the explicit clean-sample calibration button in the UI")
        from pet_inspector.ui import launch_ui
        launch_ui(cfg, args.config)
        return 0
    from pet_inspector.alerts import sound_alert
    def update(snapshot):
        if (snapshot.get("new_event") or snapshot.get("new_fault")) and cfg.audible_alert:
            sound_alert()
    engine = Engine(cfg, on_update=update)
    if args.calibrate_first:
        print("Calibrating from initial frames explicitly marked clean by operator.", flush=True)
        engine.calibrate()
    summary = engine.run()
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Interrupted; active recording is finalized by engine cleanup.", file=sys.stderr)
        raise SystemExit(130)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
