import csv
import json
import tempfile
import unittest
from contextlib import ExitStack, nullcontext
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import torch

import so101_act_preview as preview
from so101_smooth import make_smoother


class TestSmooth(unittest.TestCase):
    def setUp(self):
        self.cal = (np.zeros(6), np.ones(6)*100)
        self.cfg = dict(checkpoint=11250, axes=preview.AXES, strict_low=[0]*6, strict_high=[100]*6,
                        bounds=dict(low=[0]*6, high=[100]*6, step=[2]*6, offset=[5]*6))
        self.state = np.ones(6)*50
        self.filt = make_smoother(self.cal, self.cfg)

    def test_invalid(self):
        for dt in (0, .1, np.nan):
            with self.assertRaises(ValueError):
                make_smoother(self.cal,self.cfg).update(self.state,self.state,dt)
        with self.assertRaises(ValueError):
            self.filt.update(self.state*np.nan,self.state,1/30)
        with self.assertRaises(ValueError):
            make_smoother((self.cal[0],self.cal[1]+1),self.cfg)

    def test_conflict_latches(self):
        self.filt.update(self.state,self.state,1/30)
        with self.assertRaisesRegex(ValueError, "Empty intersection"):
            self.filt.update(self.state,self.state+10,1/30)
        with self.assertRaisesRegex(ValueError, "stopped"):
            self.filt.update(self.state,self.state,1/30)

    def test_short_interval(self):
        out = self.filt.update(self.state+10,self.state,1/60)
        np.testing.assert_allclose(out-self.state,.375)

    def test_mock_preview(self):
        for stale in (False, True):
            with self.subTest(stale=stale), ExitStack() as stack:
                root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
                run = root/"outputs/train/so101_act_50_relative"
                run.mkdir(parents=True)
                (run/"correction_011250.json").write_text(json.dumps(self.cfg))
                policy = Mock()
                policy.eval.return_value = policy
                policy.config.use_relative_actions = True
                policy.predict_action_chunk.return_value = torch.ones((1,1,6))*52
                bus = Mock(is_calibrated=True)
                bus.sync_read.return_value = dict.fromkeys(preview.AXES, 50.)
                clock = Mock()
                clock.perf_counter.side_effect = [0,.01,.012,.03,.04,.041,.15 if stale else .06,1,1]
                camera = Mock()
                camera.read_latest.return_value = np.zeros((480,640,3),np.uint8)
                for k,v in dict(ROOT=root,check_devices=Mock(),make_bus=lambda:bus,time=clock,
                                ACTPolicy=Mock(from_pretrained=Mock(return_value=policy)),
                                make_pre_post_processors=lambda *a,**kw:(lambda x:x,lambda x:x),
                                calibrated_range=lambda _:self.cal,bridge=nullcontext,
                                prepare=Mock(),ZMQCamera=lambda _:camera,OpenCVCamera=lambda _:camera,
                                OpenCVCameraConfig=Mock(),ZMQCameraConfig=Mock()).items():
                    stack.enter_context(patch.object(preview,k,v))
                stack.enter_context(patch("builtins.print"))
                with self.assertRaisesRegex(ValueError,"interval") if stale else nullcontext():
                    preview.preview(.5,False,True,11250,True)
                with next((root/"outputs/preview").glob("*.csv")).open() as f:
                    rows = list(csv.DictReader(f))
                self.assertEqual(len(rows),2)
                self.assertAlmostEqual(float(rows[0]["smooth.gripper"]),50.7)
                self.assertEqual(rows[1]["smooth.gripper"]=="",stale)
                self.assertEqual([x[0] for x in bus.method_calls],["connect","sync_read","sync_read","disconnect"])
                bus.disconnect.assert_called_once_with(disable_torque=False)
