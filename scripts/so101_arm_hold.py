"""Single supervised hold. Write only the five arm axes' current encoder values."""
import argparse
from datetime import datetime
import json
import time

from so101_act_preview import ROOT, check_devices, make_bus, positions, check_passive
from so101_calibrated_range import AXES, calibrated_range, margins
from so101_elbow_probe import read_raw
from so101_passive_snapshot import snapshot

ARM = AXES[:5]
REFERENCE = [2041,836,3026,2721,2029,1768]
LOG = ROOT/"outputs/preview/arm_hold_20261213_1127.json"


def off(bus):
    try:
        bus.sync_write("Torque_Enable",dict.fromkeys(ARM,0),normalize=False,num_retry=2)
        check_passive(bus)
    except Exception:
        for name in ARM:
            try:
                bus.write("Torque_Enable",name,0,normalize=False,num_retry=2)
            except Exception:
                continue
        check_passive(bus)


def stable_pose(bus,ref):
    if len(ref)!=6 or any(abs(x-y)>2 for x,y in zip(ref,REFERENCE,strict=True)):
        raise RuntimeError("Unexpected pose")
    for _ in range(12):
        time.sleep(.02)
        check_passive(bus)
        if read_raw(bus,"Present_Position")!=ref:
            raise RuntimeError("Pose not stationary")


def hold(bus,record):
    raw = record["before"]["raw"]
    if (any(raw["Status"]) or any(raw["Operating_Mode"]) or raw["Lock"]!=[1]*6
            or raw["Goal_Position"]!=[0,0,2984,0,0,0]):
        raise RuntimeError("Starting registers changed")
    ref = raw["Present_Position"]
    stable_pose(bus,ref)
    record["samples"] = []
    begin = last = time.monotonic()
    try:
        bus.sync_write("Goal_Position",dict(zip(ARM,ref[:5],strict=True)),normalize=False)
        if read_raw(bus,"Goal_Position")!=ref[:5]+[raw["Goal_Position"][5]]:
            raise RuntimeError("Goal readback mismatch")
        while True:
            torque = read_raw(bus,"Torque_Enable")
            status = read_raw(bus,"Status")
            current = read_raw(bus,"Present_Current")
            pos = read_raw(bus,"Present_Position")
            now = time.monotonic()
            record["samples"].append(dict(seconds=now-begin,torque=torque,status=status,
                                          current=current,position=pos))
            if torque!=[1]*5+[0] or any(status):
                raise RuntimeError("Torque or status mismatch")
            if now-last>.05 or any(abs(x-y)>3 for x,y in zip(ref,pos,strict=True)):
                raise RuntimeError("Timing or hold error")
            if now-begin>=.5:
                return "hold_complete"
            last = now
            time.sleep(.005)
    finally:
        off(bus)
        record["all_off"] = True
        time.sleep(.35)
        record["after"] = snapshot(bus)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--supervised-hold",action="store_true",required=True)
    parser.parse_args()
    check_devices()
    bus = make_bus()
    with positions(bus) as read, LOG.open("x") as f:
        record = dict(time=datetime.now().isoformat(),all_off=False)
        try:
            record["before"] = snapshot(bus)
            if min(margins(read(),calibrated_range(bus.calibration))[:5])<.3:
                raise RuntimeError("Insufficient calibration margin")
            record["result"] = hold(bus,record)
        except BaseException as exc:
            record["error"] = repr(exc)
            raise
        finally:
            json.dump(record,f,indent=2,allow_nan=False)
            print(LOG,record.get("result"),record["all_off"])


if __name__=="__main__":
    main()
