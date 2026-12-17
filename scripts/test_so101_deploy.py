import unittest
from unittest.mock import Mock

import numpy as np

from so101_deploy import AXES, bounded, shutdown, state_of, BOUNDS, SCALE
from so101_rolling import Rolling, STEP


class DeploymentTest(unittest.TestCase):
    def test_no_goal_jump(self):
        prev = np.full(6, 500)
        slew = np.array([2,2,5,2,1,0])
        goal = bounded(prev+200, prev, prev, prev-20, prev+20, slew)
        np.testing.assert_array_equal(goal, prev+slew)
        with self.assertRaises(ValueError):
            bounded(prev, prev, prev+500, prev-20, prev+20, slew)

    def test_encoder_bounds(self):
        low = np.zeros(6)
        high = np.rint((BOUNDS[1]-BOUNDS[0])/SCALE)
        np.testing.assert_allclose(state_of(high, low, high), BOUNDS[1])
        with self.assertRaises(ValueError):
            state_of(high+1, low, high)

    def test_shutdown_fallback(self):
        bus = Mock()
        bus.sync_write.side_effect = IOError
        bus.sync_read.return_value = dict.fromkeys(AXES,0)
        shutdown(bus)
        self.assertEqual(bus.write.call_count,6)
        bus.sync_read.return_value["gripper"] = 1
        with self.assertRaises(RuntimeError):
            shutdown(bus)

    def test_launch_only_once(self):
        s = np.array([0,-90,90,65,0,2.])
        chunk = np.tile(s,(100,1))
        chunk[15:,2] -= 5
        policy = Rolling()
        prev = policy.update(s,chunk,0)
        chunk[:,2] = 90
        for i in range(1,121):
            goal = policy.update(s,chunk,i/2)
            self.assertTrue((abs(goal-prev) <= STEP*.5+1e-8).all())
            if i == 70:
                self.assertLess(goal[2],89)
            prev = goal
        self.assertEqual(goal[2],90)
        with self.assertRaises(ValueError):
            policy.update(s,chunk,60)
        with self.assertRaises(ValueError):
            policy.update(s,chunk,65)

class PhaseTest(unittest.TestCase):
    def test_release_requires_pan_and_opening(self):
        from so101_deploy import Task
        task = Task()
        def update(pan, lift, grip, frame):
            return task.update(np.array([pan,lift,-31,95,0,grip]),np.zeros(6),frame)
        update(-10,35,39,40)
        task.commit = True
        for i in range(10):
            update(-12,42,16,45+i)
        self.assertEqual(task.phase, "carry_candidate")
        update(-12,23,16,62)
        update(19,23,16,85)
        self.assertEqual(task.phase, "over_box_candidate")
        update(19,36,35,100)
        self.assertEqual(task.phase, "release_candidate")
        self.assertTrue(update(19,36,35,106))

    def test_miss(self):
        from so101_deploy import Task
        task = Task()
        task.update(np.array([0,30,-14,95,0,40]), np.zeros(6), 40)
        task.commit = True
        self.assertTrue(task.update(np.array([0,30,-14,95,0,8]),np.zeros(6),50))
        self.assertEqual(task.phase,"miss")

    def test_alignment_uses_unclipped_intent(self):
        from so101_deploy import Task
        task = Task(align_only=True)
        state = np.array([-9.,36.,-28.,94.,-2.,39.])
        target = state.copy()
        target[1] += 3
        task.update(state,target,90)
        self.assertEqual(task.align,90)
        self.assertEqual(target[1],35)
        task.update(state,target,117)
        self.assertGreater(target[1],36)
        self.assertEqual(target[5],39)

    def test_wrist_requires_stable_feedback(self):
        from so101_deploy import WristGuide
        guide = WristGuide()
        for _ in range(12):
            self.assertFalse(guide.refine([440,325,63]))
        self.assertGreater(guide.pan,-1.5)
        self.assertFalse(guide.refine(None))
        for _ in range(7):
            self.assertFalse(guide.refine([415,245,58]))
        self.assertTrue(guide.refine([415,245,58]))
        self.assertFalse(guide.refine(None))

    def test_contact_limit(self):
        from so101_deploy import contact_limit
        self.assertEqual(contact_limit(1789,1987,1811,112),1933)
        self.assertEqual(contact_limit(1900,2060,2010,36),2000)
        self.assertEqual(contact_limit(1900,2250,2100,3),2176)
        self.assertEqual(contact_limit(2300,2050,1980,72),2300)

    def test_descent_requires_midpoint(self):
        from so101_deploy import Task
        task = Task()
        state = np.array([-9.,36.,-28.,94.,-2.,39.])
        target = state.copy()
        target[1] += 3
        task.update(state,target,90)
        task.update(state,target,120)
        self.assertAlmostEqual(target[1],39.52)
        self.assertTrue(task.update(state,target,123))
        self.assertEqual(task.phase,"midpoint_stop")

    def test_early_alignment(self):
        from so101_deploy import Task
        task = Task()
        state = np.array([-9.,36.,-28.,94.,-2.,39.])
        target = state.copy()
        target[1] += 3
        task.update(state,target,90)
        for frame in range(112,116):
            task.update(state,target,frame,[320,202,39])
        self.assertLess(target[0],-1.5)
        self.assertGreater(target[3],79)
        task.update(state,target,128)
        self.assertAlmostEqual(target[1],46.3)
        self.assertFalse(task.commit)

    def test_stalled_launch(self):
        from so101_deploy import Task
        task = Task()
        state = np.array([3.,-88.,94.,70.,-1.,2.])
        self.assertTrue(task.update(state,state.copy(),61))
        self.assertEqual(task.phase,"launch_lag")

    def test_external_motion_stop(self):
        from so101_board_check import in_view, descending, locate
        self.assertTrue(in_view([195,258,.79]))
        self.assertFalse(in_view([235,256,.80]))
        self.assertFalse(in_view([195,258,.48]))
        sample = dict(frame=127, state=[0,46], returning=False)
        self.assertTrue(descending(sample,"open"))
        sample["returning"] = True
        self.assertFalse(descending(sample,"open"))
        with self.assertRaises(ValueError):
            locate(np.empty((10,10)),None)

    def test_stop_latch(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from unittest.mock import patch
        from so101_deploy import guard
        with TemporaryDirectory() as tmp, patch("so101_deploy.STOP",Path(tmp)/"stop") as stop:
            guard()
            stop.touch()
            with self.assertRaisesRegex(RuntimeError,"STOP_ACT"):
                guard()
