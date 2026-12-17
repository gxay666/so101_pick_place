"""Test the optional ACT conversion, including its serialized form, on CPU."""
import tempfile
import unittest
from unittest.mock import Mock

import torch
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.factory import make_pre_post_processors
from lerobot.processor import AbsoluteActionsProcessorStep, RelativeActionsProcessorStep, bind_relative_anchor


def processors(relative):
    cfg = ACTConfig(
        device="cpu", use_relative_actions=relative,
        input_features={"observation.state": PolicyFeature(FeatureType.STATE, (6,))},
        output_features={"action": PolicyFeature(FeatureType.ACTION, (6,))},
        action_feature_names=["a","b","c","d","e","gripper.pos"],
    )
    stats = {k: {"mean": torch.arange(6).float(), "std": torch.full((6,), 2.)}
             for k in ("observation.state", "action")}
    return cfg, make_pre_post_processors(cfg, dataset_stats=stats)


class RelativeTests(unittest.TestCase):
    def setUp(self):
        self.state = torch.arange(12).float().reshape(2,6)
        self.actions = torch.arange(36).float().reshape(2,3,6)

    def verify(self, pair, relative):
        pre, post = pair
        state = self.state.clone()
        raw = self.actions.clone()
        batch = pre({"action": raw, "observation.state": state})
        expected = self.actions.clone()
        if relative:
            expected[:,:,:5] -= self.state[:,None,:5]
        torch.testing.assert_close(batch["action"], (expected-torch.arange(6))/2)
        torch.testing.assert_close(post(batch["action"]), self.actions)
        torch.testing.assert_close(self.state, state)
        torch.testing.assert_close(self.actions, raw)
        pre({"observation.state": self.state+1})
        change = torch.tensor([1.,1.,1.,1.,1.,0.]) if relative else 0.
        torch.testing.assert_close(post(batch["action"][:,0]), self.actions[:,0] + change)

    def test_absolute(self):
        cfg, pair = processors(False)
        self.assertFalse(any(isinstance(s, RelativeActionsProcessorStep) for s in pair[0].steps))
        self.assertFalse(any(isinstance(s, AbsoluteActionsProcessorStep) for s in pair[1].steps))
        self.verify(pair, False)

    def test_relative_and_reload(self):
        cfg, pair = processors(True)
        self.verify(pair, True)
        with tempfile.TemporaryDirectory() as d:
            for p in pair:
                p.save_pretrained(d)
            restored = make_pre_post_processors(cfg, pretrained_path=d)
            self.verify(restored, True)

    def test_reject_temporal_ensemble(self):
        with self.assertRaises(ValueError):
            ACTConfig(device="cpu", use_relative_actions=True, temporal_ensemble_coeff=.01, n_action_steps=1)

    def test_queued_predictions_hold_the_original_state(self):
        _, (pre, post) = processors(True)
        policy = Mock()
        policy.count_queued_actions.side_effect = [0, 2, 1, 0]
        self.assertIsNotNone(bind_relative_anchor(policy, pre))
        chunk = pre({"action": self.actions, "observation.state": self.state})["action"]
        for i in (1, 2):
            pre({"observation.state": self.state + i})
            torch.testing.assert_close(post(chunk[:, i]), self.actions[:, i])
        pre({"observation.state": self.state + 3})
        expected = self.actions[:, 0].clone()
        expected[:, :5] += 3
        torch.testing.assert_close(post(chunk[:, 0]), expected)


if __name__ == "__main__":
    unittest.main()
