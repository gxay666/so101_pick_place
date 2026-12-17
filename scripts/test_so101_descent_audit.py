import unittest

import numpy as np

from so101_descent_audit import compare_windows, contains, lag_alarm, last_open, screen


class OfflineTest(unittest.TestCase):
    def test_last_open_before_close(self):
        s = np.zeros((5, 6))
        s[:, 5] = [38, 30, 22, 19, 40]
        self.assertEqual(last_open(s, 3), 1)
        self.assertEqual(last_open(s, 3, 38), 0)
        self.assertIsNone(last_open(s, 3, 39))

    def test_window_excludes_validation(self):
        rows = [dict(validation=v, open_mark=[x, 240, 56], held_mark=[410, 245, 60])
                for v, x in [(False, 460), (True, 415)]]
        w = compare_windows(rows)
        self.assertEqual(w["validation"]["open_mark"]["open_mark"], 0)
        self.assertEqual(w["validation"]["open_mark"]["deployed"], 1)
        for missing in (None, [], [np.nan, 240, 56]):
            self.assertFalse(contains(w["boxes"]["open_mark"], missing))

    def test_one_vote_per_episode(self):
        q = np.array([-2, 40, -25, 95, 0, 38], float)
        refs = [dict(episode=i, states=np.tile(q, (10, 1)), opened=0, close=9,
                     open_frame=8) for i in range(3)]
        self.assertEqual(screen(q, refs[:1])["reason"], "insufficient_support")
        self.assertEqual(screen(q, refs)["reason"], "within_sample_range")
        q[3] = 80
        self.assertEqual(screen(q, refs)["reason"], "wrist_outside")
        q[3] = np.nan
        self.assertEqual(screen(q, refs)["reason"], "invalid_or_closed")

    def test_lag_is_causal_and_resets(self):
        r = dict(returning=False, phase="open", state=[0, 40, -25, 80, 0, 38],
                 goal=[0, 15, 16], pos=[0, 0, 0])
        for override in (dict(returning=True), dict(phase="closing"), dict(goal=[0, 20, 14])):
            seq = [r, r, r | override, r, r]
            self.assertIsNone(lag_alarm(seq))
            self.assertEqual(lag_alarm(seq+[r]), 6)
            self.assertIsNone(lag_alarm(seq+[r], 20))
