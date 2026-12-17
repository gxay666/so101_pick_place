import unittest
from unittest.mock import patch
from types import SimpleNamespace

from so101_gripper_once import check
from so101_passive_snapshot import snapshot
from test_so101_arm_hold import ArmBus, REFERENCE


class GripBus(ArmBus):
    def __init__(self,fault):
        super().__init__(fault)
        self.reg["Goal_Position"]=REFERENCE[:5]+[0]
        self.calibration={"gripper":SimpleNamespace(id=6,drive_mode=0,range_min=1754,range_max=3183)}

    def write(self,key,name,value,normalize,**kw):
        assert name=="gripper" and not normalize
        self.reg[key][5]=value
        if key=="Goal_Position":
            self.goals.append(value)
            self.reg["Torque_Enable"][5]=1
            if self.fault=="timeout":
                raise ConnectionError()
            if self.fault!="blocked":
                self.reg["Present_Position"][5]=value

    def read(self,key,name,**kw):
        return self.sync_read(key)[name]


class TestGrip(unittest.TestCase):
    @patch("so101_gripper_once.time.sleep")
    @patch("so101_gripper_once.time.monotonic")
    def test_empty(self,clock,sleep):
        clock.side_effect=(i/200 for i in range(5000))
        for fault in ("timeout","blocked","ok"):
            bus=GripBus(fault)
            rec={"before":snapshot(bus)}
            if fault=="ok":
                self.assertEqual(check(bus,rec),"closed_near_start")
                self.assertEqual(bus.goals[-1],1768)
                self.assertEqual(max(bus.goals),1888)
            else:
                with self.assertRaises((RuntimeError,ConnectionError)):
                    check(bus,rec)
            self.assertEqual(bus.reg["Torque_Enable"],[0]*6)
