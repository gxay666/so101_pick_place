"""Log raw follower registers without writing, enabling or configuring any joint."""
from datetime import datetime
import json

from so101_act_preview import ROOT, check_devices, make_bus, positions, check_passive
from so101_calibrated_range import AXES


def snapshot(bus):
    check_passive(bus)
    result = {}
    for key in ("Torque_Enable", "Operating_Mode", "Present_Position", "Goal_Position",
                "Status", "Lock", "CW_Dead_Zone", "CCW_Dead_Zone", "P_Coefficient",
                "I_Coefficient", "D_Coefficient", "Torque_Limit", "Present_Load",
                "Present_Current", "Present_Voltage", "Present_Temperature"):
        values = bus.sync_read(key, normalize=False, num_retry=2)
        if set(values) != set(AXES):
            raise RuntimeError(f"Incomplete {key}")
        result[key] = [values[name] for name in AXES]
    check_passive(bus)
    return dict(axes=AXES, raw=result,
                delta_ticks=[g-p for g,p in zip(result["Goal_Position"], result["Present_Position"],strict=True)])


if __name__ == "__main__":
    check_devices()
    bus = make_bus()
    with positions(bus) as read:
        data = snapshot(bus)
        data["state"] = read().tolist()
    path = ROOT/"outputs/preview"/datetime.now().strftime("passive_%Y%m%d_%H%M%S_%f.json")
    with path.open("x") as f:
        json.dump(data,f,indent=2,allow_nan=False)
    print(path, data)
