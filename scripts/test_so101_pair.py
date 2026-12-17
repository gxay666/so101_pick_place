import unittest
from concurrent.futures import Future
from unittest.mock import patch
import time

import numpy as np
from so101_pair import REF,run,validate,advance
from so101_calibrated_range import AXES,load_calibration
from so101_passive_snapshot import snapshot
from test_so101_arm_hold import ArmBus


class PairBus(ArmBus):
    def __init__(self,fault):
        super().__init__(fault)
        self.reg["Present_Position"]=REF.tolist()
        self.reg["Goal_Position"]=[2073,832,3025,2871,2030,0]
        self.calibration=load_calibration()

    def sync_write(self,key,values,normalize,**kw):
        assert "gripper" not in values and not normalize
        for name,x in values.items():
            j=AXES.index(name)
            self.reg[key][j]=x
            if key=="Goal_Position":
                self.reg["Torque_Enable"][j]=1
                if self.fault=="follow" or (self.fault=="elbow_only" and j==2):
                    self.reg["Present_Position"][j]=x
        if key=="Goal_Position":
            self.goals.append(self.reg[key][2:4])
            if self.fault=="missing_torque":
                self.reg["Torque_Enable"][1]=0
            if self.fault=="partial":
                self.reg[key][2]=0


class TestPair(unittest.TestCase):
    @patch("so101_pair.time.sleep")
    @patch("so101_pair.time.perf_counter")
    def test_pair(self,clock,sleep):
        clock.side_effect=(i/1000 for i in range(100000))
        for fault in ("follow","still","elbow_only","partial","missing_torque","stale","conflict","unknown_goal"):
            bus=PairBus(fault)
            if fault=="unknown_goal":
                bus.reg["Goal_Position"][1]=0
            rec=dict(before=snapshot(bus),votes=[],samples=[])
            def submit(state):
                f=Future()
                delta=-np.ones((4,5))
                if bus.goals and fault=="conflict":
                    delta[2,3]=2
                f.set_result((time.perf_counter()-(1 if bus.goals and fault=="stale" else 0),delta.tolist()))
                return f
            args=(bus,lambda: np.array([-5,-94,96,73,0,1]),submit,rec)
            if fault in ("follow","still","elbow_only"):
                self.assertEqual(run(*args),"returned" if fault=="follow" else "departure_unconfirmed")
                self.assertEqual(bus.goals[-1],REF[2:4].tolist())
                self.assertTrue((REF[2:4]-np.min(bus.goals,axis=0)<=[56,22]).all())
                self.assertTrue((abs(np.diff(bus.goals,axis=0))<=[5,2]).all())
            else:
                with self.assertRaises((RuntimeError,ValueError)):
                    run(*args)
                self.assertLessEqual(len(bus.goals),1)
            if fault=="missing_torque":
                self.assertEqual(rec["diagnostics"][0]["torque"][1],0)
            self.assertEqual(bus.reg["Torque_Enable"],[0]*6)

    def test_reject(self):
        with self.assertRaises(ValueError):
            advance(REF[2:4],REF[2:4],REF[2:4]+[0,9],False)
        with self.assertRaises(ValueError):
            validate((0,np.full((4,5),np.nan)),.01)
