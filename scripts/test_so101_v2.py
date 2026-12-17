"""Offline regression against the retained 50-episode dataset. No hardware or training."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import yaml

import so101_v2 as v2


class NewCollectionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.checked = v2.check(v2.DATA.with_name("pick_place_50"))

    def test_new_and_resume(self):
        for resume in (False, True):
            cmd = v2.record_command(5, resume)
            self.assertIn(f"--resume={str(resume).lower()}", cmd)
            self.assertIn(f"--dataset.root={v2.DATA}", cmd)
            self.assertNotIn("pick_place_50", " ".join(cmd))
            cameras = next(s.split("=", 1)[1] for s in cmd if s.startswith("--robot.cameras="))
            self.assertEqual(set(yaml.safe_load(cameras)), {"top", "wrist"})

    def test_reference_statistics(self):
        from lerobot.datasets.io_utils import load_stats
        expected = load_stats(v2.DATA.with_name("pick_place_50_relative"))
        actual, order = v2.train_stats(*self.checked)
        self.assertEqual(order[-10:], list(range(4, 50, 5)))
        for key in ("observation.state", "action"):
            for metric in ("mean", "std"):
                np.testing.assert_allclose(actual[key][metric], expected[key][metric], atol=1e-6)

    def test_five_episode_command(self):
        eps, table, features = self.checked
        small = eps[:5], table.slice(0, eps[4]["dataset_to_index"]), features
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            data = base/"pick_place_v2"
            (data/"meta").mkdir(parents=True)
            with patch.object(v2, "DATA", data), patch.object(v2, "ROOT", base), patch.object(v2.subprocess, "run") as run:
                v2.train(small, 500)
                cmd = run.call_args.args[0]
                self.assertIn("--dataset.episodes=[0, 1, 2, 3, 4]", cmd)
                self.assertIn("--dataset.eval_split=0.2", cmd)
                self.assertIn("--policy.use_relative_actions=true", cmd)
                self.assertNotIn("pick_place_50", " ".join(cmd))
                self.assertTrue((base/"pick_place_v2_relative_5_500/meta/stats.json").is_file())
                self.assertFalse((data/"meta/stats.json").exists())
                with self.assertRaises(SystemExit):
                    v2.train(small, 500)
                run.assert_called_once()
