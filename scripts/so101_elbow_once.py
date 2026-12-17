"""Single supervised elbow check at the measured 2026-12-13 pose. Not an ACT runner."""
import argparse
import json
import time
from datetime import datetime

from so101_act_preview import ROOT, check_devices, make_bus, positions, check_passive
from so101_calibrated_range import calibrated_range, margins

ELBOW = "elbow_flex"
LOG = ROOT/"outputs/preview/elbow_once_20261213_1109.jsonl"


def pulse(bus, event):
    def get(key):
        return bus.read(key, ELBOW, normalize=False)

    def put(key, value):
        bus.write(key, ELBOW, value, normalize=False)

    check_passive(bus)
    start = get("Present_Position")
    if start != 3026 or get("Operating_Mode") != 0 or get("Lock") != 1:
        raise RuntimeError("Pose, mode or lock changed")
    cal = bus.calibration[ELBOW]
    goal = start-5
    if (cal.id,cal.drive_mode,cal.range_min,cal.range_max) != (3,0,824,3032):
        raise RuntimeError("Unexpected calibration")
    event("precheck",start,get("Goal_Position"))
    samples = []
    target_acknowledged = False
    # Writing a position may energize this servo. Never attempt an unpowered preload.
    if get("Goal_Position") != start:
        raise RuntimeError("Unaligned goal: no writes allowed")
    try:
        check_passive(bus)
        if get("Goal_Position") != start or get("Present_Position") != start:
            raise RuntimeError("Alignment changed")
        event("aligned",start)
        begin = time.monotonic()
        put("Torque_Enable",1)
        if (get("Torque_Enable") != 1 or get("Goal_Position") != start
                or get("Present_Position") != start or time.monotonic()-begin > .08):
            raise RuntimeError("Hold check failed")
        put("Goal_Position",goal)
        target_acknowledged = True
        if get("Goal_Position") != goal:
            raise RuntimeError("Target mismatch")
        while time.monotonic()-begin < .25:
            pos = get("Present_Position")
            samples.append((time.monotonic()-begin,pos))
            if not goal-2 <= pos <= start+1:
                raise RuntimeError("Unexpected movement")
            time.sleep(.008)
    finally:
        try:
            bus.write("Torque_Enable",ELBOW,0,normalize=False,num_retry=3)
            check_passive(bus)
            event("verified_all_off",get("Present_Position"))
        finally:
            event("planned_goal_acknowledged_samples",goal,target_acknowledged,samples)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--supervised-once",action="store_true",required=True)
    parser.parse_args()
    check_devices()
    bus = make_bus()
    with positions(bus) as read:
        bounds = calibrated_range(bus.calibration)
        for _ in range(10):
            check_passive(bus)
            state = read()
            if ((margins(state,bounds)<0).any() or
                    abs(state-[-8.22,-91.47,96.53,60.13,-1.80,.98]).max()>.25):
                raise RuntimeError("Not at the verified pose")
            time.sleep(.03)
        # An existing record blocks another attempt even after a partial failure.
        with LOG.open("x") as f:
            def event(name,*values):
                line = json.dumps([datetime.now().isoformat(),name,*values],allow_nan=False)
                print(line,file=f,flush=True)
                print(line,flush=True)
            event("before",state.tolist())
            pulse(bus,event)
            time.sleep(.35)
            check_passive(bus)
            event("after",read().tolist())


if __name__ == "__main__":
    main()
