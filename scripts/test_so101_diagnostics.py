import unittest
from unittest.mock import Mock

import numpy as np

from so101_calibrated_range import AXES
from so101_departure import describe
from so101_grip_timing import events
from so101_passive_snapshot import snapshot


class Diagnostics(unittest.TestCase):
    def test_snapshot_read_only_and_order(self):
        bus = Mock()
        bus.sync_read.side_effect = lambda key,**kw: dict(reversed(list(zip(AXES,
            range(6) if key=="Present_Position" else [0]*6))))
        self.assertEqual(snapshot(bus)["delta_ticks"],[0,-1,-2,-3,-4,-5])
        self.assertTrue(all(c[0]=="sync_read" for c in bus.method_calls))

    def test_torque_check_fails_closed(self):
        bus = Mock()
        bus.sync_read.return_value = dict.fromkeys(AXES,1)
        with self.assertRaises(RuntimeError):
            snapshot(bus)

    def test_stationary_gap(self):
        s = np.array([95.]*16+[94.5,91.])
        r = describe(s,s-1)
        self.assertEqual(r["frame"],16)
        self.assertEqual(r["preceding_gap"],1.)
        self.assertEqual(r["stationary_frames"],15)

    def test_gripper_dwell(self):
        self.assertEqual(events([0,22,23,4,22,25,20,0,0,0,20,20,0]),dict(open=4,close=7))
        with self.assertRaises(ValueError):
            events([0,np.nan])

    def test_handoff_direction(self):
        from so101_start_handoff import first_run, start_votes
        x = np.full((6,31),-1.)
        x[0,25] = 1.
        self.assertEqual(first_run(start_votes(x),5),5)
        self.assertIsNone(first_run([True,False,True],2))
        self.assertIsNone(first_run([],3))

    def test_start_budget_is_fixed(self):
        from so101_start_shadow import check
        n = 100
        t = np.arange(n)/30
        angle = 96.-np.linspace(0,.3,n)
        offsets = np.full((n,31),-12.)
        offsets[:,0]=2
        result = check(t,angle,offsets)
        self.assertEqual(result["first_decreasing"],0)
        self.assertEqual(result["shadow_end"],"budget_exhausted")
        self.assertAlmostEqual(result["shadow_peak_deg"],25*360/4095)
        offsets[0,20]=1
        self.assertEqual(check(t,angle,offsets)["shadow_end"],"rejected")
        offsets[0,20]=-1
        t[4:]+=.1
        self.assertEqual(check(t,angle,offsets)["shadow_end"],"rejected")

    def test_monitor(self):
        from so101_monitor import read_monitor
        bus=Mock()
        bus.motors={name:Mock(id=i,model="sts3215") for i,name in enumerate(AXES,1)}
        raw=bytearray(31)
        raw[0]=1
        raw[25]=4
        raw[16:18]=(3025).to_bytes(2,"little")
        raw[29:31]=(16).to_bytes(2,"little")
        read=bus._connected_bus.sync_read_raw_with_error
        read.return_value=[(raw,0)]*6
        self.assertEqual(read_monitor(bus),([1]*6,[4]*6,[16]*6,[3025]*6))
        for invalid in ([(raw,1)]*6,[(raw[:7],0)]*6,[(raw,0)]*5):
            read.return_value=invalid
            with self.assertRaises(RuntimeError):
                read_monitor(bus)
