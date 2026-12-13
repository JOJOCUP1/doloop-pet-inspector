"""Meaningful software tests on known artificial image targets.

Run from the project directory: python -m unittest discover -s tests -v
These tests intentionally do not claim to inspect the user's unavailable footage.
"""
from __future__ import annotations

import csv
from contextlib import closing
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from pet_inspector.config import Config
from pet_inspector.core import Engine


def flat_frame(width=160, height=120, level=128):
    return np.full((height, width, 3), level, dtype=np.uint8)


def dot(frame, center=(80, 60), value=35, radius=4):
    frame = frame.copy()
    cv2.circle(frame, center, radius, (value, value, value), -1)
    return frame


def contains(box, x, y):
    return box["x"] <= x < box["x"] + box["w"] and box["y"] <= y < box["y"] + box["h"]


class TemporaryTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="pet_inspector_test_")
        self.root = Path(self.temp.name)
        self.addCleanup(self.temp.cleanup)

    def config(self, **changes):
        args = dict(output_dir=str(self.root / "runs"),
                    reference_file=str(self.root / "reference.npz"),
                    roi=(0, 0, 1, 1), calibration_frames=5,
                    playback_realtime=False, audible_alert=False,
                    pre_seconds=.5, post_seconds=.4,
                    max_event_seconds=1.5, cooldown_seconds=.2,
                    record_fps=10, record_max_width=0)
        args.update(changes)
        return Config(**args).validate()

    def engine(self, **changes):
        engine = Engine(self.config(**changes))
        engine.set_reference([flat_frame() for _ in range(5)], save=False)
        return engine


class ConfigurationTests(TemporaryTest):
    def test_invalid_inputs_and_unknown_keys_are_rejected(self):
        invalid = [
            {"roi": (0, 0, 1.1, 1)}, {"roi": (0, 0, 0, 1)},
            {"threshold": float("nan")}, {"threshold": -1},
            {"min_area_px": 0}, {"confirm_frames": 0},
            {"record_fps": 0}, {"pre_seconds": -1},
            {"max_event_seconds": .1, "post_seconds": 1},
            {"source": "http://example.com/video.mp4"}, {"source": -1},
            {"mm_per_px_x": 0}, {"detection_mode": "magic_ai"},
        ]
        for changes in invalid:
            with self.subTest(changes=changes), self.assertRaises((ValueError, TypeError)):
                self.config(**changes)
        with self.assertRaises(ValueError):
            Config.from_dict({"threshhold": 15})

    def test_configuration_roundtrip(self):
        cfg = self.config(roi=(.1, .2, .7, .6), mm_per_px_x=.25, mm_per_px_y=.3)
        path = self.root / "config.json"
        cfg.save(path)
        self.assertEqual(Config.load(path).to_dict(), cfg.to_dict())


class DetectionTests(TemporaryTest):
    def test_clean_sequence_has_no_candidates(self):
        engine = self.engine()
        # Small sensor variation must remain below both contrast thresholds.
        rng = np.random.default_rng(33)
        for index in range(30):
            frame = np.clip(128 + rng.normal(0, 1, (120, 160, 3)), 0, 255).astype(np.uint8)
            result = engine.process_frame(frame, source_time_s=index / 30)
            self.assertFalse(result.illumination_fault)
            self.assertFalse(result.confirmed)
            self.assertEqual(result.boxes, [])

    def test_dark_and_bright_targets_are_localized(self):
        for value in (35, 225):
            with self.subTest(target_value=value):
                engine = self.engine(mm_per_px_x=.2, mm_per_px_y=.3)
                result = engine.process_frame(dot(flat_frame(), (84, 57), value))
                self.assertTrue(result.confirmed)
                self.assertFalse(result.illumination_fault)
                matches = [b for b in result.boxes if contains(b, 84, 57)]
                self.assertTrue(matches, f"Target center not in boxes: {result.boxes}")
                box = matches[0]
                self.assertLessEqual(box["w"], 24, "Candidate should be localized, not image-sized")
                self.assertAlmostEqual(box["width_mm"], box["w"] * .2)
                self.assertAlmostEqual(box["height_mm"], box["h"] * .3)

    def test_global_lighting_change_is_a_fault_not_a_material_event(self):
        engine = self.engine()
        for level in (178, 78, 255):
            with self.subTest(level=level):
                result = engine.process_frame(flat_frame(level=level))
                self.assertTrue(result.illumination_fault)
                self.assertFalse(result.confirmed)
                self.assertTrue(result.fault_reason)

    def test_roi_excludes_background_and_returns_full_image_coordinates(self):
        engine = self.engine(roi=(.25, .25, .5, .5))
        ignored = engine.process_frame(dot(flat_frame(), (15, 15)))
        self.assertFalse(ignored.confirmed)
        inside = engine.process_frame(dot(flat_frame(), (80, 60)))
        self.assertTrue(inside.confirmed)
        self.assertTrue(any(contains(b, 80, 60) for b in inside.boxes))

    def test_exclusion_regions_suppress_a_known_stationary_obstruction(self):
        engine = self.engine(exclusion_rois=[(.4, .4, .2, .2)])
        ignored = engine.process_frame(dot(flat_frame(), (80, 60)))
        self.assertFalse(ignored.confirmed)
        visible = engine.process_frame(dot(flat_frame(), (40, 40)))
        self.assertTrue(visible.confirmed)

    def test_saved_reference_roundtrip_and_geometry_guard(self):
        cfg = self.config()
        original = Engine(cfg)
        original.set_reference([flat_frame() for _ in range(5)], save=True)
        restored = Engine(cfg)
        restored.load_reference()
        self.assertFalse(restored.process_frame(flat_frame()).confirmed)
        self.assertTrue(restored.process_frame(dot(flat_frame())).confirmed)
        with self.assertRaises(ValueError):
            restored.process_frame(flat_frame(width=200))
        changed_roi = Engine(self.config(roi=(.1, .1, .8, .8)))
        with self.assertRaises(ValueError):
            changed_roi.load_reference()


class RecordingTests(TemporaryTest):
    def test_two_short_lighting_faults_each_keep_evidence_and_increment_ui_count(self):
        path = self.root / "short_faults.mp4"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (160, 120))
        self.assertTrue(writer.isOpened())
        try:
            for index in range(10):
                writer.write(flat_frame(level=178 if index in (2, 3, 5, 6) else 128))
        finally:
            writer.release()
        updates = []
        engine = Engine(self.config(source=str(path)), on_update=updates.append)
        engine.set_reference([flat_frame() for _ in range(5)], save=False)
        summary = engine.run()
        self.assertEqual(summary["event_count"], 0, "Lighting faults must not become material events")
        self.assertEqual(summary["fault_interval_count"], 2)
        counts = [item["fault_count"] for item in updates]
        self.assertEqual(counts, sorted(counts), "Displayed fault count must never move backward")
        self.assertEqual([item["fault_count"] for item in updates if item["new_fault"]], [1, 2])
        run_dir = Path(summary["run_dir"])
        with (run_dir / "acquisition_faults.csv").open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 2)
        self.assertLess(float(rows[1]["start_source_s"]) - float(rows[0]["start_source_s"]), 1,
                        "The regression fixture must exercise events less than one second apart")
        self.assertNotEqual(rows[0]["first_image"], rows[1]["first_image"])
        for row in rows:
            self.assertEqual(int(row["frame_count"]), 2)
            self.assertGreaterEqual(int(row["snapshot_count"]), 1)
            self.assertTrue(row["first_image"])
            self.assertIsNotNone(cv2.imread(str(run_dir / row["first_image"])))

    def test_capture_pre_post_and_eof_artifacts_match_csv_and_sqlite(self):
        path = self.root / "input.mp4"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (160, 120))
        self.assertTrue(writer.isOpened(), "MP4 writer must be available for the deliverable")
        try:
            for index in range(60):
                frame = flat_frame()
                if 20 <= index <= 22 or 57 <= index <= 59:
                    frame = dot(frame, center=(80, 45 + index % 10))
                writer.write(frame)
        finally:
            writer.release()
        updates = []
        engine = Engine(self.config(source=str(path)), on_update=updates.append)
        engine.set_reference([flat_frame() for _ in range(5)], save=False)
        summary = engine.run()
        self.assertEqual(summary["frame_count"], 60)
        self.assertEqual(summary["event_count"], 2, summary)
        self.assertTrue(updates, "Operator UI must receive updates")
        run_dir = Path(summary["run_dir"])
        with (run_dir / "events.csv").open(encoding="utf-8-sig", newline="") as handle:
            csv_rows = list(csv.DictReader(handle))
        with closing(sqlite3.connect(run_dir / "events.sqlite")) as connection:
            connection.row_factory = sqlite3.Row
            db_rows = [dict(r) for r in connection.execute("SELECT * FROM events ORDER BY event_id")]
        self.assertEqual(len(csv_rows), 2)
        self.assertEqual(len(db_rows), 2)
        self.assertEqual([r["event_id"] for r in csv_rows], [str(r["event_id"]) for r in db_rows])
        first, last = csv_rows
        self.assertLessEqual(float(first["clip_start_s"]), float(first["source_time_s"]) - .4)
        self.assertGreaterEqual(float(first["clip_end_s"]), 2.5)
        self.assertEqual(last["close_reason"], "eof")
        self.assertLess(float(last["clip_end_s"]), 6.01)
        self.assertLess(float(last["post_available_s"]), float(last["post_requested_s"]),
                        "EOF must disclose the missing requested post-event interval")
        for row, db_row in zip(csv_rows, db_rows):
            self.assertEqual(row["timestamp"], db_row["timestamp"])
            self.assertEqual(row["close_reason"], db_row["close_reason"])
            self.assertTrue(json.loads(row["boxes_json"]))
            self.assertRegex(row["timestamp"], r"\d{4}-\d{2}-\d{2}T")
            for key in ("defect_image", "annotated_image"):
                image_path = Path(row[key])
                if not image_path.is_absolute():
                    image_path = run_dir / image_path
                self.assertIsNotNone(cv2.imread(str(image_path)), f"Undecodable {key}: {image_path}")
            clip = Path(row["clip_file"])
            if not clip.is_absolute():
                clip = run_dir / clip
            capture = cv2.VideoCapture(str(clip))
            self.assertTrue(capture.isOpened(), str(clip))
            decoded = 0
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                self.assertEqual(frame.shape[:2], (120, 160))
                decoded += 1
            capture.release()
            self.assertEqual(decoded, int(row["frame_count"]))
            self.assertGreater(decoded, 2)
            self.assertAlmostEqual(float(row["clip_fps"]), 10)


if __name__ == "__main__":
    unittest.main(verbosity=2)
