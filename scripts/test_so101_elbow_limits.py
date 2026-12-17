import unittest
import numpy as np

from so101_elbow_limits import next_goal, verify_direction


class ElbowLimits(unittest.TestCase):
    def test_fixed_origin_and_tracking_gap(self):
        for initial in range(3027,3030):
            for previous in range(initial-56,initial+1):
                for pos in range(max(previous-2,initial-10),min(previous+45,initial+1)+1):
                    goal=next_goal(initial,previous,pos)
                    if goal is not None:
                        self.assertTrue(0<previous-goal<=5)
                        self.assertTrue(initial-goal<=56)
                        self.assertTrue(abs(pos-goal)<=45)

    def test_stops(self):
        self.assertIsNone(next_goal(3029,2984,3029))
        self.assertIsNone(next_goal(3029,3000,3018))
        for inputs in [(3029,3029,3031),(3029,3029,3026),(3029,2960,3029),(3029,2983,3029)]:
            with self.assertRaises(ValueError):
                next_goal(*inputs)

    def test_direction(self):
        z=np.zeros((5,6))
        d=-np.ones((5,3))
        t=np.arange(5)/30
        verify_direction(z,d,t)
        for args in ((z,d,t*3),(z,-d,t),(z,d*np.nan,t),(z[:4],d[:4],t[:4])):
            with self.assertRaises(ValueError):
                verify_direction(*args)

    def test_trials(self):
        from unittest.mock import patch
        from test_so101_elbow_probe import FakeBus
        from so101_confirm_start import attempt, REFERENCE
        from so101_passive_snapshot import snapshot
        for fault in ("timeout","still","no_torque","reverse"):
            bus=FakeBus(fault)
            with patch("test_so101_elbow_probe.START",REFERENCE):
                data={"before":snapshot(bus)}
                if fault=="still":
                    self.assertEqual(attempt(bus,data),"limited")
                    self.assertEqual(bus.target,3029-45)
                else:
                    with self.assertRaises((ValueError,RuntimeError,ConnectionError)):
                        attempt(bus,data)
                self.assertEqual(bus.torque,0)
