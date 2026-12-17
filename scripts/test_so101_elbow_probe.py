import unittest
from types import SimpleNamespace
from unittest.mock import patch

from so101_elbow_probe import AXES, JOINT, START, run_probe


class FakeBus:
    def __init__(self,fault):
        self.fault = fault
        self.calibration = {JOINT:SimpleNamespace(id=3,drive_mode=0,range_min=824,range_max=3032)}
        self.torque = 0
        self.target = 3021
        self.writes = []

    def sync_read(self,key,**kwargs):
        values = dict(Present_Position=START.copy(),Lock=[1]*6,
                      Torque_Enable=[0,0,self.torque,0,0,0],
                      Goal_Position=[0,0,self.target,0,0,0]).get(key,[0]*6)
        if key=="Present_Position":
            if self.fault=="unstable":
                values[0]+=1
            if self.torque and self.fault=="reverse":
                values[2]+=2
            if self.torque and self.fault=="move" and self.target==3016:
                values[2]-=3
        return dict(zip(AXES,values))

    def read(self,key,motor,**kwargs):
        return self.sync_read(key)[motor]

    def write(self,key,motor,value,**kwargs):
        if motor!=JOINT or kwargs["normalize"]:
            raise AssertionError("Unexpected write")
        self.writes.append((key,value))
        if key=="Torque_Enable" and value==0:
            self.torque=0
        elif key=="Goal_Position":
            self.torque=int(self.fault!="no_torque")
            self.target=value
            if self.fault=="timeout":
                raise ConnectionError()
        else:
            raise AssertionError("Unexpected register")


class ProbeTests(unittest.TestCase):
    @patch("so101_elbow_probe.time.sleep")
    @patch("so101_elbow_probe.time.monotonic")
    def test_boundaries(self,clock,sleep):
        clock.side_effect=(i/100 for i in range(10000))
        for fault in ("unstable","timeout","no_torque","reverse","move","still"):
            with self.subTest(fault=fault):
                bus=FakeBus(fault)
                data={}
                if fault in ("move","still"):
                    result=run_probe(bus,data)
                    self.assertEqual(result,"motion_detected" if fault=="move" else "no_clear_motion")
                else:
                    with self.assertRaises((RuntimeError,ConnectionError)):
                        run_probe(bus,data)
                self.assertEqual(bus.torque,0)
                if fault=="unstable":
                    self.assertFalse(bus.writes)
                else:
                    self.assertEqual(bus.writes[-1],("Torque_Enable",0))
                    n={"still":6,"move":3}.get(fault,1)
                    self.assertEqual(bus.writes[:-1],[("Goal_Position",3026-i*5) for i in range(n)])
