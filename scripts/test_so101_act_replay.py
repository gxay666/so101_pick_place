import unittest

import numpy as np

from so101_act_replay import replay, screen


class TestReplay(unittest.TestCase):
    def test_queue_restarts_and_truncates(self):
        chunks = np.arange(5*3*6).reshape(5,3,6)
        np.testing.assert_array_equal(replay(chunks, 1), chunks[:,0])
        np.testing.assert_array_equal(replay(chunks, 3), np.vstack((chunks[0],chunks[3,:2])))
        with self.assertRaises(ValueError):
            replay(chunks, 4)

    def test_no_overlap_stops_and_identifies_axis(self):
        state = np.zeros((3,6))
        state[1,4] = 10
        bounds = (-np.ones(6)*20, np.ones(6)*20, np.ones(6), np.ones(6))
        out, stop = screen(np.zeros_like(state),state,np.arange(3)/30,bounds)
        self.assertIsNone(out)
        self.assertEqual(stop["frame"],1)
        self.assertEqual(list(stop["conflicts"]),["wrist_roll"])

    def test_clipped_grip_and_stale_frame(self):
        state = np.zeros((2,6))
        bounds = (np.zeros(6),np.ones(6)*20,np.ones(6),np.ones(6))
        out, stop = screen(state-1,state,[0,1/30],bounds)
        self.assertIsNone(stop)
        np.testing.assert_array_equal(out,state)
        self.assertIsNone(screen(state,state,[0,1],bounds)[0])


if __name__ == "__main__":
    unittest.main()
