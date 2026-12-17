import unittest
from unittest.mock import patch

from so101_arm_hold import ARM, AXES, REFERENCE, hold
from so101_passive_snapshot import snapshot


class ArmBus:
    def __init__(self,fault):
        self.fault=fault
        self.reg={"Torque_Enable":[0]*6,"Present_Position":REFERENCE.copy(),
                  "Lock":[1]*6,"Goal_Position":[0,0,2984,0,0,0]}
        self.goals=[]

    def sync_read(self,key,**kwargs):
        return dict(zip(AXES,self.reg.get(key,[0]*6)))

    def sync_write(self,key,values,normalize,**kwargs):
        assert not normalize and tuple(values)==ARM
        self.reg[key][:5]=list(values.values())
        if key=="Goal_Position":
            self.goals.append(list(values.values()))
            self.reg["Torque_Enable"][:5]=[1]*5
            if self.fault=="partial":
                self.reg[key][4]=0
            if self.fault=="drift":
                self.reg["Present_Position"][1]+=4
            if self.fault=="timeout":
                raise ConnectionError()


class TestHold(unittest.TestCase):
    @patch("so101_arm_hold.time.sleep")
    @patch("so101_arm_hold.time.monotonic")
    def test_isolation(self,clock,sleep):
        clock.side_effect=(i/100 for i in range(1000))
        for fault in ("partial","drift","timeout","ok"):
            bus=ArmBus(fault)
            result={"before":snapshot(bus)}
            if fault=="ok":
                self.assertEqual(hold(bus,result),"hold_complete")
            else:
                with self.assertRaises((RuntimeError,ConnectionError)):
                    hold(bus,result)
            self.assertEqual(bus.reg["Torque_Enable"],[0]*6)
            self.assertEqual(bus.goals,[REFERENCE[:5]])
