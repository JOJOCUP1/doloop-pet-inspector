"""No physical camera access: spatial detection and bounded latest-frame behavior."""

import json
from pathlib import Path
import queue
import sys
import threading
import time

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pet_inspector import core
from pet_inspector.config import Config
from pet_inspector.core import Engine, LatestFrameCapture


def test_spatial_has_no_clean_learning_and_detects_first_frame(tmp_path):
    cfg = Config(detection_mode="spatial", roi=(0, 0, 1, 1), reference_file=str(tmp_path / "absent.npz"))
    engine = Engine(cfg)
    clean = np.full((180, 320, 3), 160, np.uint8)
    defective = clean.copy()
    defective[70:77, 90:97] = 30
    for _ in range(4):
        result = engine.process_frame(defective)
        assert result.confirmed
        assert any(box["x"] <= 93 < box["x"] + box["w"] for box in result.boxes)
    assert engine.reference is None
    assert engine.metadata["calibration_frames"] == 0
    assert not engine.metadata["clean_sample_confirmed_by_caller"]
    assert not Path(cfg.reference_file).exists()
    assert not engine.process_frame(clean).confirmed
    assert not engine.process_frame(np.full_like(clean, 210)).confirmed
    saturated = engine.process_frame(np.full_like(clean, 255))
    assert saturated.illumination_fault and not saturated.confirmed


def test_spatial_exclusion_and_brightness_bounds():
    cfg = Config(detection_mode="spatial", roi=(0, 0, 1, 1), exclusion_rois=[(.2, .2, .3, .3)])
    engine = Engine(cfg)
    frame = np.full((200, 200, 3), 150, np.uint8)
    frame[60:67, 60:67] = 20
    assert not engine.process_frame(frame).confirmed
    result = engine.process_frame(np.full_like(frame, 4))
    assert result.illumination_fault
    with pytest.raises(ValueError):
        Config(spatial_min_brightness=250, spatial_max_brightness=5).validate()


class ControlledCapture:
    def __init__(self):
        self.frames = queue.Queue()
        self.released = False

    def read(self):
        item = self.frames.get(timeout=2)
        return item is not None, item

    def release(self):
        self.released = True


def wait_received(reader, count):
    deadline = time.perf_counter() + 2
    while reader.stats()["captured_frames"] < count:
        assert time.perf_counter() < deadline
        time.sleep(.001)


def test_latest_slot_replaces_old_frames_and_exposes_read_failure():
    capture = ControlledCapture()
    reader = LatestFrameCapture(capture).start()
    for value in (1, 2, 3):
        capture.frames.put(np.full((4, 4, 3), value, np.uint8))
        wait_received(reader, value)
    packet = reader.take(.1)
    assert packet.sequence == 3 and packet.frame[0, 0, 0] == 3
    assert packet.received_at <= time.perf_counter()
    assert packet.received_epoch <= time.time()
    assert reader.stats()["dropped_frames"] == 2
    assert reader.stats()["pending_frames"] == 0
    capture.frames.put(None)
    with pytest.raises(RuntimeError, match="Camera read failed"):
        reader.take(1)
    assert reader.close() and capture.released
    assert reader.stats()["camera_read_failures"] == 1


class FastFakeCapture:
    def __init__(self):
        self.released = False
        self.frame = np.full((180, 320, 3), 160, np.uint8)

    def read(self):
        time.sleep(.002)
        return True, self.frame.copy()

    def get(self, prop):
        return {cv2.CAP_PROP_FPS: 120, cv2.CAP_PROP_FRAME_WIDTH: 320,
                cv2.CAP_PROP_FRAME_HEIGHT: 180, cv2.CAP_PROP_FRAME_COUNT: 0,
                cv2.CAP_PROP_FOURCC: cv2.VideoWriter_fourcc(*"MJPG")}.get(prop, 0)

    def getBackendName(self):
        return "FAKE_TEST_CAMERA"

    def release(self):
        self.released = True


def test_camera_run_is_latest_only_and_clears_stale_physical_scale(tmp_path, monkeypatch):
    capture = FastFakeCapture()
    monkeypatch.setattr(core, "open_capture", lambda cfg: capture)
    updates = []
    cfg = Config(source=0, detection_mode="spatial", output_dir=str(tmp_path),
                 reference_file=str(tmp_path / "never_created.npz"), roi=(0, 0, 1, 1),
                 max_frames=5, mm_per_px_x=.1, mm_per_px_y=.1)
    engine = Engine(cfg, on_update=updates.append)
    original = engine.process_frame

    def slow_process(frame, source_time_s=0):
        time.sleep(.02)
        return original(frame, source_time_s)

    monkeypatch.setattr(engine, "process_frame", slow_process)
    report = engine.run()
    assert capture.released
    assert report["frame_count"] == 5
    assert report["dropped_frames"] > 0
    assert report["capture_metrics"]["captured_frames"] > 5
    assert report["max_frame_age_ms"] >= 20
    assert report["max_analysis_gap_ms"] > 0
    assert report["config"]["mm_per_px_x"] is None
    assert report["config"]["mm_per_px_y"] is None
    assert any("scale cleared" in warning for warning in report["warnings"])
    frames = [u for u in updates if u.get("preview_bgr") is not None]
    assert all(a["source_time_s"] < b["source_time_s"] for a, b in zip(frames, frames[1:]))
    assert frames[-1]["captured_frames"] > frames[-1]["frame_index"]
    persisted = json.loads((Path(report["run_dir"]) / "session.json").read_text())
    assert persisted["capture_metrics"]["dropped_frames"] == report["dropped_frames"]
    assert not Path(cfg.reference_file).exists()


def test_camera_dimension_change_is_rejected_and_released(tmp_path, monkeypatch):
    capture = FastFakeCapture()
    monkeypatch.setattr(core, "open_capture", lambda cfg: capture)
    engine = Engine(Config(source=0, detection_mode="spatial", output_dir=str(tmp_path), max_frames=5))
    original = engine.process_frame

    def changing_process(frame, source_time_s=0):
        result = original(frame, source_time_s)
        capture.frame = np.full((200, 320, 3), 160, np.uint8)
        time.sleep(.02)
        return result

    monkeypatch.setattr(engine, "process_frame", changing_process)
    with pytest.raises(RuntimeError, match="dimensions changed"):
        engine.run()
    assert capture.released
