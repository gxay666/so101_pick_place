"""Offline tests for intervention collection helpers and validator. No hardware or model."""
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from so101_calibrated_range import calibrated_range, load_calibration
from so101_check_intervention import validate_directory
from so101_intervention_record import clip_manual_target, relative_desired


class ManualMappingTest(unittest.TestCase):
    def test_relative_leader_moves_from_anchor(self):
        anchor = np.array([0, 50, -45, 96, -3, 6], dtype=float)
        l0 = np.array([10, 20, 30, 40, 50, 60], dtype=float)
        l1 = l0 + np.array([1, -2, 3, 0, -1, 5])
        out = relative_desired(anchor, l0, l1)
        np.testing.assert_allclose(out, anchor + np.array([1, -2, 3, 0, -1, 5]))

    def test_invalid_leader_rejected(self):
        with self.assertRaises(ValueError):
            relative_desired(np.zeros(6), np.zeros(6), np.array([0, 0, np.nan, 0, 0, 0]))

    def test_clip_bounds_offset_and_step(self):
        bounds = (
            np.full(6, -100.0), np.full(6, 100.0),
            np.array([5, 10, 10, 5, 5, 10]), np.array([1, 2, 2, 1, 1, 2]),
        )
        state = np.zeros(6)
        previous = np.zeros(6)
        desired = np.array([50, 50, 50, 50, 50, 50], dtype=float)
        target, clipped = clip_manual_target(desired, state, previous, 1 / 30, bounds)
        np.testing.assert_allclose(target, bounds[3])
        self.assertTrue(clipped.all())

    def test_clip_uses_dt_scale_and_bounds(self):
        bounds = (
            np.full(6, -10.0), np.full(6, 10.0),
            np.full(6, 20.0), np.full(6, 2.0),
        )
        state = np.zeros(6)
        previous = np.zeros(6)
        target, clipped = clip_manual_target(np.full(6, 1.0), state, previous, 1 / 60, bounds)
        np.testing.assert_allclose(target, np.full(6, 1.0))
        self.assertFalse(clipped.any())
        target2, clipped2 = clip_manual_target(np.full(6, 8.0), state, previous, 1 / 60, bounds)
        np.testing.assert_allclose(target2, np.full(6, 1.0))
        self.assertTrue(clipped2.all())
        target3, _ = clip_manual_target(np.full(6, 2.0), np.zeros(6), np.zeros(6), 1 / 30, bounds)
        np.testing.assert_allclose(target3, np.full(6, 2.0))
        target4, _ = clip_manual_target(np.full(6, 100.0), np.zeros(6), np.zeros(6), 1 / 30, bounds)
        np.testing.assert_allclose(target4, np.full(6, 2.0))

    def test_nan_rejected(self):
        with self.assertRaises(ValueError):
            clip_manual_target(np.full(6, np.nan), np.zeros(6), np.zeros(6), 1 / 30,
                               (np.full(6, -100.0), np.full(6, 100.0), np.full(6, 10.0), np.full(6, 2.0)))


class ValidatorTest(unittest.TestCase):
    def _build(self, root):
        bounds = calibrated_range(load_calibration())
        (root / "raw").mkdir()
        (root / "videos").mkdir()
        (root / "meta").mkdir()
        rows = []
        for i, (t, mode) in enumerate([(0.0, "policy"), (0.04, "policy"), (0.08, "takeover")]):
            row = {
                "seconds": t,
                "state": [0.0, -90.0, 90.0, 70.0, 0.0, 1.0],
                "target": [0.0, -89.0, 89.0, 69.0, 0.0, 2.0],
                "leader_raw": [0.0, -90.0, 90.0, 70.0, 0.0, 1.0],
                "mode": mode,
                "intervention": mode == "takeover",
            }
            if mode == "policy":
                row["policy_raw"] = row["target"]
                row["policy_target"] = row["target"]
            else:
                row["leader_commanded_target"] = row["target"]
            rows.append(row)
        raw_path = root / "raw" / "episode_0000.jsonl"
        raw_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        stamps = [r["seconds"] for r in rows]
        for cam in ("top", "wrist"):
            path = root / "videos" / f"episode_0000_{cam}.mp4"
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (640, 480))
            try:
                for _ in rows:
                    writer.write(np.zeros((480, 640, 3), dtype=np.uint8))
            finally:
                writer.release()
            (root / "videos" / f"episode_0000_{cam}_timestamps.json").write_text(json.dumps(stamps))
        meta = {
            "episode_id": 0,
            "reason": "shallow_descent",
            "status": "complete",
            "ended_reason": "manual_finish",
            "write_attempted": True,
            "takeover_start_s": 0.08,
            "raw_log": str(raw_path),
            "outcome": {"toy_in_box": True, "knocked_or_moved": False, "notes": ""},
            "valid_positive_candidate": True,
            "video": {
                cam: {
                    "timestamps_path": str(root / "videos" / f"episode_0000_{cam}_timestamps.json"),
                    "frames": len(rows),
                }
                for cam in ("top", "wrist")
            },
        }
        (root / "meta" / "episode_0000.json").write_text(json.dumps(meta))
        # bounds variable intentionally used to ensure calibration loads in test environment
        self.assertTrue(len(bounds[0]) == 6)

    def test_valid_synthetic_episode_and_missing_video(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._build(root)
            report = validate_directory(root)
            self.assertEqual(report["total"], 1)
            self.assertEqual(report["passed"], 1, report)
            self.assertEqual(report["valid_positive_candidates"], 1)
            (root / "videos" / "episode_0000_wrist.mp4").unlink()
            report2 = validate_directory(root)
            self.assertEqual(report2["failed"], 1)
            self.assertTrue(any("缺少视频" in e for e in report2["episodes"][0]["errors"]))

    def test_out_of_calibration_state_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._build(root)
            raw_path = root / "raw" / "episode_0000.jsonl"
            rows = [json.loads(line) for line in raw_path.read_text().splitlines()]
            rows[0]["state"] = [1000.0, -90.0, 90.0, 70.0, 0.0, 1.0]
            raw_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
            report = validate_directory(root)
            self.assertEqual(report["failed"], 1)
            self.assertTrue(any("超出校准范围" in e for e in report["episodes"][0]["errors"]))


if __name__ == "__main__":
    unittest.main()
