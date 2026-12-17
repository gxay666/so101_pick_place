import time
import unittest
from concurrent.futures import Future
from unittest.mock import patch

import numpy as np

from so101_short_loop import run, REF, gate, short_goal
from so101_calibrated_range import AXES
from so101_passive_snapshot import snapshot
from test_so101_arm_hold import ArmBus


class LoopBus(ArmBus):
    def __init__(self,fault):
        super().__init__(fault)
        self.reg["Goal_Position"]=REF[:5]+[1768]
        self.reg["Present_Position"]=REF.copy()
        self.steps=[]

    def read(self,key,name,normalize):
        return self.sync_read(key)[name]

    def write(self,key,name,value,normalize):
        assert key=="Goal_Position" and name==AXES[2] and not normalize
        self.steps.append(value)
        self.reg[key][2]=value
        if self.fault=="follow":
            self.reg["Present_Position"][2]=value


class LoopTest(unittest.TestCase):
    def test_gate(self):
        for stamp,d in [(0,[-1]*3),(1,[1,-1,-1]),(1,[float("nan")]*3)]:
            with self.assertRaises(RuntimeError):
                gate((stamp,d),1.)
        with self.assertRaises(ValueError):
            short_goal(3026,3026,3028)

    @patch("so101_short_loop.calibrated_range",return_value=(-np.ones(6)*180,np.ones(6)*180))
    @patch("so101_short_loop.time.sleep")
    @patch("so101_short_loop.time.perf_counter")
    def test_follow_or_abort(self,clock,delay,bounds):
        clock.side_effect=(i/1000 for i in range(30000))
        for fault in ("follow","still","partial","reverse","hang"):
            bus=LoopBus(fault)
            bus.calibration={}
            r={"before":snapshot(bus)}
            def submit(state):
                f=Future()
                if bus.goals and fault=="hang":
                    return f
                delta=1 if bus.goals and fault=="reverse" else -1
                f.set_result((time.perf_counter(),[delta]*3))
                return f
            args=bus,lambda:np.zeros(6),submit,r
            if fault in ("follow","still"):
                self.assertEqual(run(*args),"displacement_stop" if fault=="follow" else "envelope_stop")
                self.assertGreaterEqual(min(bus.steps),REF[2]-45)
            else:
                with self.assertRaises(RuntimeError):
                    run(*args)
                self.assertEqual(bus.steps,[])
            self.assertTrue(r["all_off"])
            self.assertEqual(bus.reg["Torque_Enable"],[0]*6)

    @patch("so101_short_loop.calibrated_range",return_value=(-np.ones(6)*180,np.ones(6)*180))
    @patch("so101_short_loop.time.sleep")
    @patch("so101_short_loop.time.perf_counter")
    def test_roundtrip(self,clock,delay,bounds):
        clock.side_effect=(i/1000 for i in range(30000))
        for fault in ("follow","still"):
            bus=LoopBus(fault)
            bus.calibration={}
            bus.reg["Goal_Position"][2]=2971
            r={"before":snapshot(bus)}
            def submit(state):
                f=Future()
                f.set_result((time.perf_counter(),[-1]*3))
                return f
            self.assertEqual(run(bus,lambda:np.zeros(6),submit,r,True),"returned")
            self.assertTrue(r["all_off"])
            self.assertEqual(bus.steps[-1],REF[2])
            self.assertGreaterEqual(min(bus.steps),REF[2]-90)
            j=np.argmin(bus.steps)
            self.assertTrue((np.diff(bus.steps[j:])>0).all())
            self.assertTrue((np.diff(bus.steps[j:])<=3).all())

    def test_fresh_pair(self):
        from threading import Lock
        from types import SimpleNamespace
        from so101_short_loop import fresh_pair
        def camera(stamp):
            return SimpleNamespace(frame_lock=Lock(),latest_timestamp=stamp,latest_frame=np.zeros(1))
        a,b = camera(1.),camera(1.01)
        last=[0.,0.]
        with patch("so101_short_loop.time.perf_counter",return_value=1.015):
            frames,_=fresh_pair(a,b,last)
        self.assertEqual(last,[1.,1.01])
        self.assertIsNot(frames["top"],a.latest_frame)
        for previous in (last,[0.,0.]):
            start=1.015 if previous==last else 1.07
            with patch("so101_short_loop.time.perf_counter",side_effect=[start,start,start,start+.15]):
                with self.assertRaises(TimeoutError):
                    fresh_pair(a,b,previous)
