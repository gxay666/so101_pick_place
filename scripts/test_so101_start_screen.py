import unittest

import numpy as np

from so101_start_screen import register_conflicts, screen


class StartScreenTest(unittest.TestCase):
    def setUp(self):
        self.state = np.zeros((6,6))
        self.target = np.tile([0,.2,-.2,0,0,.5], (6,1))
        self.bounds = (-np.ones(6),np.ones(6))
        self.bounds[0][-1] = 0

    def test_reset_on_invalid_direction_or_negative_grip(self):
        for j,value in [(5,-.01),(1,-.1),(2,.2),(4,1.1)]:
            t = self.target.copy()
            t[2,j] = value
            self.assertEqual(screen(self.state,t,self.bounds)["first_end"],5)
            t[-1,j] = value
            self.assertIsNone(screen(self.state,t,self.bounds)["first_end"])

    def test_nonfinite_or_missing_data(self):
        self.target[1,1] = np.nan
        with self.assertRaises(ValueError):
            screen(self.state,self.target,self.bounds)
        with self.assertRaises(ValueError):
            screen(self.state[:2],self.target[:2],self.bounds)

    def test_stale_goals(self):
        raw = dict(Present_Position=[2073,830,3028,2736,2028,1775],
                   Goal_Position=[2073,832,3025,2871,2030,0],
                   Torque_Enable=[0]*6,Status=[0]*6)
        self.assertEqual(register_conflicts(raw)["mismatch_axes"],[2,3,5])
