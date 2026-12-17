import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from so101_elbow_once import ELBOW, pulse
from so101_calibrated_range import AXES


class TestOnce(unittest.TestCase):
    def test_stops_and_single_write(self):
        for fault in ("preload","hold","drift","ok"):
            with self.subTest(fault=fault):
                bus = Mock()
                bus.calibration = {ELBOW:SimpleNamespace(id=3,drive_mode=0,range_min=824,range_max=3032)}
                bus.sync_read.return_value = dict.fromkeys(AXES,0)
                reg = dict(Present_Position=3026,Goal_Position=0 if fault=="preload" else 3026,Operating_Mode=0,Lock=1,Torque_Enable=0)
                def write(key,motor,value,**kw):
                    self.assertEqual(motor,ELBOW)
                    reg[key]=value
                    if fault=="hold" and key=="Torque_Enable" and value:
                        raise ConnectionError()
                    if fault=="drift" and value==3021:
                        reg["Present_Position"]=3029
                bus.write.side_effect=write
                bus.read.side_effect=lambda k,m,**kw:reg[k]
                if fault=="ok":
                    pulse(bus,Mock())
                else:
                    with self.assertRaises((RuntimeError,ConnectionError)):
                        pulse(bus,Mock())
                if fault=="preload":
                    bus.write.assert_not_called()
                self.assertEqual(reg["Torque_Enable"],0)
                self.assertEqual(sum(c.args[2]==3021 for c in bus.write.call_args_list),int(fault in ("ok","drift")))
