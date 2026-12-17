import unittest

import numpy as np
import torch

from so101_check_bc import check_step, predict


class CheckBC(unittest.TestCase):
    def setUp(self):
        self.zero = np.zeros(6)
        self.bounds = (self.zero, self.zero + 10, self.zero + 3, self.zero + 1)

    def test_clip(self):
        x = check_step([-1, 0, 2, 3, 4, 5], self.zero, self.zero, 1/60, self.bounds)
        np.testing.assert_allclose(x, [0, 0, .5, .5, .5, .5])

    def test_reject(self):
        for dt in [0, -1, .1, np.nan]:
            with self.assertRaises(ValueError):
                check_step(self.zero, self.zero, self.zero, dt, self.bounds)
        for state in [self.zero + 100, self.zero + np.nan, self.zero[:5]]:
            with self.assertRaises(ValueError):
                check_step(self.zero, state, self.zero, 1/30, self.bounds)

    def test_inference(self):
        images = np.zeros((1, 60, 80, 6), np.uint8)
        state = self.zero[None].astype(np.float32)
        with self.assertRaises(ValueError):
            predict(None, images[..., :3], state)
        with self.assertRaises(ValueError):
            predict(lambda x, y: torch.full_like(y, torch.inf), images, state)


if __name__ == "__main__":
    unittest.main()
