import unittest

import numpy as np

from so101_pair_handoff import audit


class PairAuditTest(unittest.TestCase):
    def setUp(self):
        self.state = np.zeros((16, 6))
        self.state[:, 2:4] = -np.arange(16)[:, None]
        self.chunks = np.repeat(self.state[:, None, :], 31, axis=1) - 1

    def test_forecast_reversal_does_not_change_observed_direction(self):
        self.chunks[:, 20:, 3] += 2
        report = audit(self.state, self.chunks)
        self.assertEqual(report["near"]["first_deg"], 4)
        self.assertEqual(report["near"]["both_decreased_next_5"], 7)
        self.assertEqual(report["future"]["frames"], 0)
        self.assertEqual(report["wrist_20_1"]["opposite_wrist"], 7)

    def test_stationary_wrist_is_not_joint_motion(self):
        self.assertEqual(audit(self.state, self.chunks)["both_moving"]["frames"], 7)
        self.state[:, 3] = 0
        report = audit(self.state, self.chunks)
        self.assertEqual(report["feedback"]["frames"], 7)
        self.assertEqual(report["both_moving"]["frames"], 0)

    def test_missing_future_and_invalid_predictions(self):
        with self.assertRaises(ValueError):
            audit(self.state[:-1], self.chunks[:-1])
        self.chunks[4, 5, 2] = np.nan
        with self.assertRaises(ValueError):
            audit(self.state, self.chunks)
