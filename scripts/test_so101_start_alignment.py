import unittest

import numpy as np

from so101_start_alignment import align, events, limit_steps, retime, variants, warp


class AlignmentTest(unittest.TestCase):
    def setUp(self):
        self.x = np.zeros((2, 100, 6))
        self.x[:, :, 0] = np.arange(100)
        self.x[:, 15:, 2] = -3
        self.bounds = (-100*np.ones(6), 100*np.ones(6))

    def test_three_consecutive_and_coverage(self):
        self.x[0, 4:6, 2] = -2
        self.x[1, :80, 2] = 0
        self.assertEqual(events(self.x)["start"], [15, 80])
        ids, rows = align(self.x, 61)
        self.assertEqual(ids.tolist(), [0])
        self.assertEqual(rows[0, 0, 0], 15)
        with self.assertRaises(ValueError):
            retime(self.x, 34, 5)

    def test_time_map(self):
        result = retime(self.x, 34, 5)
        np.testing.assert_array_equal(result[0, [0, 34, 64, 94, 99], 0], [0, 15, 50, 75, 80])
        np.testing.assert_allclose(result[:, 34:95], warp(self.x[:, 15:76], 5))
        self.assertTrue((np.diff(result[:, :, 0]) > 0).all())
        np.testing.assert_allclose(retime(self.x, 15, 0), self.x)

    def test_no_extrapolation(self):
        with self.assertRaises(ValueError):
            retime(self.x, 10, 0)

    def test_hold_and_fade(self):
        self.x[:, 0, [1, 2, 5]] = [-3, 4, -2]
        state = np.zeros((2, 6))
        state[:, 1] = -99
        result = dict(variants(self.x, state, self.bounds))
        self.assertEqual(result["clip"][0, 0, 1], -1)
        np.testing.assert_array_equal(result["hold"][:, 0], 0)
        np.testing.assert_array_equal(result["fade_raw"][:, 0], 0)
        np.testing.assert_array_equal(result["fade_raw"][:, 30:], self.x[:, 30:])
        np.testing.assert_array_equal(result["raw"], self.x)
        self.assertEqual(events(result["hold"])["start"], [15, 15])

    def test_step_limit_from_start(self):
        self.x[:, 0, 1] = 4
        out = limit_steps(self.x, np.ones(6))
        self.assertEqual(out[0, 0, 1], 1)
        self.assertLessEqual(abs(np.diff(out, axis=1)).max(), 1)
        np.testing.assert_array_equal(out[0, 15:18, 2], [-1, -2, -3])

    def test_reject_invalid(self):
        self.x[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            list(variants(self.x, np.zeros((2, 6)), self.bounds))


if __name__ == "__main__":
    unittest.main()
