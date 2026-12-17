import unittest
from unittest.mock import Mock, call
import numpy as np

from so101_act_preview import AXES, positions


class PreviewTests(unittest.TestCase):
    def test_read_only(self):
        bus = Mock(is_calibrated=True)
        bus.sync_read.return_value = dict(reversed(list(zip(AXES, range(6)))))
        with positions(bus) as read:
            np.testing.assert_array_equal(read(), np.arange(6))
        self.assertEqual(bus.method_calls, [
            call.connect(), call.sync_read("Present_Position", num_retry=2),
            call.disconnect(disable_torque=False),
        ])

    def test_calibration_mismatch(self):
        bus = Mock(is_calibrated=False)
        with self.assertRaises(RuntimeError), positions(bus):
            self.fail("should not yield")
        self.assertEqual(bus.method_calls, [call.connect(),call.disconnect(disable_torque=False)])

    def test_communication_error(self):
        bus = Mock(is_calibrated=True)
        bus.sync_read.side_effect = ConnectionError("test")
        with self.assertRaises(ConnectionError), positions(bus) as read:
            read()
        self.assertEqual(bus.method_calls, [
            call.connect(), call.sync_read("Present_Position", num_retry=2),
            call.disconnect(disable_torque=False),
        ])


class PassiveTests(unittest.TestCase):
    def test_requires_six_disabled(self):
        from so101_act_preview import check_passive
        bus = Mock()
        bus.sync_read.return_value = dict.fromkeys(AXES,0)
        check_passive(bus)
        bus.sync_read.assert_called_once_with("Torque_Enable", normalize=False, num_retry=2)
        for invalid in ({},dict.fromkeys(AXES,1),dict.fromkeys(AXES[:-1],0)):
            bus.sync_read.return_value = invalid
            with self.assertRaises(RuntimeError):
                check_passive(bus)


if __name__ == "__main__":
    unittest.main()
