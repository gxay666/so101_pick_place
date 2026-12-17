"""Offline regression checks. No camera, serial connection or model loading."""
import unittest
from unittest.mock import Mock, patch

import numpy as np

from so101_smolvla_control import Predictor, Queue, constrain
from so101_v2_rollout import retry_start


class StartupTest(unittest.TestCase):
    @patch("torch.cuda.current_stream")
    @patch("so101_smolvla_control.time.perf_counter")
    def test_warmup_only_on_idle_stream(self, clock, stream):
        predictor = Predictor.__new__(Predictor)
        predictor.graph = Mock()
        predictor.last_gpu_work = 1.0
        clock.return_value = 1.2
        stream.return_value.query.return_value = False
        self.assertFalse(predictor.warm_if_idle(10))
        stream.return_value.query.return_value = True
        self.assertFalse(predictor.warm_if_idle(28))
        self.assertTrue(predictor.warm_if_idle(10))
        clock.return_value = 1.25
        self.assertFalse(predictor.warm_if_idle(11))
        predictor.graph.replay.assert_called_once_with()

    def test_timeout_then_fresh(self):
        record = {"write_attempted": False, "last_decision": {"infer_ms": 139.83}}
        self.assertTrue(retry_start(record, 0.164701, True))
        self.assertFalse(retry_start(record, 0.052, True))
        self.assertEqual(len(record["startup_discards"]), 1)

    def test_no_retry_during_motion(self):
        self.assertFalse(retry_start({"write_attempted": True}, 0.165, True))
        self.assertFalse(retry_start({}, 0.165, False))

    def test_bounded_retries(self):
        record = {"write_attempted": False, "last_decision": {}}
        for _ in range(3):
            self.assertTrue(retry_start(record, 0.165, True))
        with self.assertRaises(TimeoutError):
            retry_start(record, 0.165, True)


class FeedbackTest(unittest.TestCase):
    def setUp(self):
        self.queue = Queue()
        self.state = np.zeros(6)
        self.chunk = np.zeros((50, 6))

    def test_drop_and_reject(self):
        self.state[1] = 35.30
        self.chunk[:, 1] = -44.54
        first = self.chunk.copy()
        first[0] = self.state
        self.queue.next(self.state, lambda: first)
        with self.assertRaises(ValueError):
            self.queue.next(self.state, lambda: self.chunk)
        self.assertIn("discarded", self.queue.info)

    def test_reverse(self):
        self.chunk[1, 1] = -8
        self.queue.next(self.state, lambda: self.chunk)
        self.state[1] = 2
        self.queue.next(self.state, lambda: self.chunk)
        self.assertEqual(self.queue.info["index"], 0)
        self.assertIn("discarded", self.queue.info)

    def test_limits(self):
        bounds = (-np.ones(6)*100, np.ones(6)*100)
        target = constrain(self.state+19, self.state, self.state,
                           bounds, np.ones(6)*20, np.ones(6)*30)
        self.assertTrue((abs(target-19) < 1e-4).all())
        with self.assertRaises(ValueError):
            constrain(self.state, self.state, self.state+30,
                      bounds, np.ones(6)*20, np.ones(6)*6)

    def test_wall_clock_index(self):
        # A 21.8 Hz loop must consume actions at 30 Hz semantic time.
        clock = [0.95]
        with patch("so101_smolvla_control.time.perf_counter", side_effect=lambda: clock[0]):
            clock[0] = 1.0
            raw = self.queue.next(self.state, lambda: self.chunk, observation_time=0.95)
            self.assertEqual(self.queue.info["index"], 1)
            clock[0] = 1.045
            self.queue.next(self.state, lambda: self.chunk, observation_time=0.95)
            self.assertEqual(self.queue.info["index"], 2)
            self.queue.next(self.state, lambda: self.chunk, observation_time=0.95)
            self.assertEqual(self.queue.info["index"], 3)
            clock[0] = 1.132
            self.queue.next(self.state, lambda: self.chunk, observation_time=0.95)
            self.assertEqual(self.queue.info["index"], 5)


    def test_invalid(self):
        self.chunk[1, 1] = np.nan
        with self.assertRaises(ValueError):
            self.queue.next(self.state, lambda: self.chunk)


if __name__ == "__main__":
    unittest.main()
