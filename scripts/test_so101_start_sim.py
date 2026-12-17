import unittest

import numpy as np

from so101_elbow_model import Response, crossing, rollout
from so101_start_sim import simulate


class StartSimTests(unittest.TestCase):
    def test_no_label_across_episode_boundary(self):
        data = {i:(np.full(12,i*30.),np.full(12,i*30.)) for i in range(2)}
        model = Response(data,[0,1],3)
        self.assertEqual(len(model.next_velocity),22)
        np.testing.assert_array_equal(model.next_velocity,0.)
        y,_ = rollout(model,0.,[1.]*5)
        self.assertIsNone(crossing(y,.5))

    def test_direction_disagreement(self):
        z = np.linspace(96,80,60)
        model = Response({0:(z,z-3)},[0],3)
        offsets = np.ones((60,31))
        outcome = simulate(model,z,offsets,5.,"direction_only")
        self.assertEqual(outcome["reason"],"direction_disagreement")
        self.assertEqual(outcome["max_command_gap"],0.)

    def test_stationary_bounded(self):
        z = np.linspace(96,80,60)
        model = Response({0:(np.full(10,96.),np.full(10,94.))},[0],3)
        result = simulate(model,z,-np.ones((60,31)),2.2,"direction_only")
        self.assertLessEqual(result["max_command_gap"],2.2)
        self.assertEqual(result["peak"],0.)
