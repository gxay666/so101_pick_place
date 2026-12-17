import unittest

import numpy as np

from so101_act_correct import analyze, correct


class TestCorrection(unittest.TestCase):
    def setUp(self):
        self.bounds = (np.array([-10,-10,-10,-10,-10,0]),
                       np.array([10,10,10,10,10,100]), np.ones(6)*3, np.ones(6)*2)
        self.state = np.zeros((2,6))
        self.raw = np.full((2,6), 120.)

    def test_range_and_short_interval(self):
        self.state[:] = [9,-9,0,0,0,99]
        self.raw[:,1] = -20
        out, _ = correct(self.raw, self.state, [0,1/60], self.bounds)
        np.testing.assert_allclose(out[1], [10,-10,3,3,3,100])
        self.raw[:,5] = -10
        self.state[:,5] = 0
        out, _ = correct(self.raw, self.state, [0,1/30], self.bounds)
        np.testing.assert_array_equal(out[:,5], 0)

    def test_episode_reset_and_offset_conflict(self):
        self.state[1,2] = -9
        rows = [(i,self.raw,self.state,[0,1/30],self.state) for i in range(2)]
        report, out, strict = analyze(rows, self.bounds)
        np.testing.assert_array_equal(out[0], out[2])
        self.assertTrue(np.isnan(strict).all())
        self.assertEqual(report["corrected"]["step_frames"], 0)
        self.assertEqual(report["strict_stops"]["1"]["frame"], 1)

    def test_invalid_inputs(self):
        for t in ([0,0], [0,1], [0,np.nan]):
            with self.assertRaises(ValueError):
                correct(self.raw, self.state, t, self.bounds)
        for bad in (np.nan, 11):
            self.state[0,0] = bad
            with self.assertRaises(ValueError):
                correct(self.raw, self.state, [0,1/30], self.bounds)
        self.state[0,0] = 0
        self.raw[0,0] = np.inf
        with self.assertRaises(ValueError):
            correct(self.raw, self.state, [0,1/30], self.bounds)

    def test_strict_intersection_and_offset(self):
        low, high, offset, step = self.bounds
        strict_bounds = (low, np.minimum(high, [1,9,9,9,9,80]), offset, step)
        report, out, strict = analyze(
            [(0,self.raw,self.state,[0,1/30],self.state)], self.bounds, strict_bounds
        )
        self.assertEqual(out[1,0], 4)
        self.assertEqual(strict[1,0], 1)
        self.assertEqual(strict[1,1], 3)
        self.assertEqual(report["strict"]["offset_frames"], 0)
        self.assertEqual(report["corrected"]["offset_frames"], 1)
