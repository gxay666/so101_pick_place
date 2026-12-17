import unittest

import numpy as np
from lerobot.motors import MotorCalibration

from so101_calibrated_range import AXES, calibrated_range, margins, range_report


class CalibrationTest(unittest.TestCase):
    def setUp(self):
        self.cal = {key: MotorCalibration(i, 0, 0, 826, 2997) for i, key in enumerate(AXES, 1)}

    def test_degree_and_gripper_endpoints(self):
        lo, hi = calibrated_range(self.cal)
        self.assertAlmostEqual(lo[1], -95.42857143)
        self.assertEqual((lo[5], hi[5]), (0, 100))
        self.assertTrue((margins([lo, hi], (lo, hi)) == 0).all())

    def test_overlapping_violations(self):
        bounds = calibrated_range(self.cal)
        pred = np.array([[0, -98, 98, 0, 0, -1], [0, 0, 0, 0, 0, 101]])
        summary = range_report(pred, bounds)
        self.assertEqual(summary["any_joint"], 1)
        self.assertEqual(summary["any_channel"], 2)
        self.assertEqual(summary["per_axis"]["gripper"], 2)
        self.assertLess(margins(pred, bounds)[0, 1], 0)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            margins([np.nan] * 6, calibrated_range(self.cal))
        self.cal["wrist_roll"].range_max = 826
        with self.assertRaises(ValueError):
            calibrated_range(self.cal)


if __name__ == "__main__":
    unittest.main()
