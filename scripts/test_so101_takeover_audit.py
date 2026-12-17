import unittest

import numpy as np

from so101_takeover_audit import summarize


class TakeoverAuditTest(unittest.TestCase):
    def test_first_and_future_are_separate(self):
        for n in (5, 6):
            offsets = np.zeros((31,n))
            offsets[0, 1:3] = [-2, 2]
            offsets[1, -1] = 1
            offsets[2, -1] = 2
            result = summarize([dict(state=np.zeros(6), chunk=offsets)], (-np.ones(6), np.ones(6)))
            self.assertEqual(result['first_any'], 1)
            self.assertEqual(result['first_outside'], [0, 1, 1] + [0]*(n-3))
            self.assertEqual(result['any_by_index'][:3], [1, 0, 1])
            offsets[0, 1] = np.nan
            with self.assertRaises(ValueError):
                summarize([dict(state=np.zeros(6), chunk=offsets)], (-np.ones(6), np.ones(6)))
