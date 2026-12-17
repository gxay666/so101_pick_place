"""Supervised, one-shot elbow response test. Never called from policy code."""
import argparse
import json
from datetime import datetime
import time

from so101_act_preview import ROOT, check_devices, make_bus, positions, check_passive
from so101_calibrated_range import AXES
from so101_passive_snapshot import snapshot

JOINT = "elbow_flex"
START = [2041,871,3026,2721,2027,1768]
LOG = ROOT/"outputs/preview/elbow_response_20261213_1114.json"


def read_raw(bus,key):
    values = bus.sync_read(key,normalize=False)
    return [values[k] for k in AXES]


def run_probe(bus,record):
    before = record["before"] = snapshot(bus)
    raw = before["raw"]
    c = bus.calibration[JOINT]
    if (c.id,c.drive_mode,c.range_min,c.range_max)!=(3,0,824,3032):
        raise RuntimeError("Unexpected elbow calibration")
    if (raw["Operating_Mode"]!=[0]*6 or raw["Lock"]!=[1]*6 or any(raw["Status"])
            or raw["Goal_Position"]!=[0,0,3021,0,0,0] or raw["Present_Position"]!=START):
        raise RuntimeError("Starting registers changed")
    for _ in range(10):
        time.sleep(.025)
        check_passive(bus)
        if read_raw(bus,"Present_Position")!=START:
            raise RuntimeError("Pose changed")
    record["samples"] = []
    start = time.monotonic()
    last = start
    try:
        for gap in (0,5,10,15,20,25):
            target = START[2]-gap
            if time.monotonic()-last>.05 or time.monotonic()-start>1.15:
                raise RuntimeError("Timeout before target")
            record["attempted"] = target
            # Even the initial hold can enable torque. Do not enable against a stale goal.
            bus.write("Goal_Position",JOINT,target,normalize=False)
            if bus.read("Goal_Position",JOINT,normalize=False)!=target:
                raise RuntimeError("Goal mismatch")
            begin = time.monotonic()
            while True:
                pos = read_raw(bus,"Present_Position")
                torque = read_raw(bus,"Torque_Enable")
                status = bus.read("Status",JOINT,normalize=False)
                current = bus.read("Present_Current",JOINT,normalize=False)
                load = bus.read("Present_Load",JOINT,normalize=False)
                now = time.monotonic()
                record["samples"].append(dict(seconds=now-start,goal=target,position=pos,
                                              torque=torque,status=status,current=current,load=load))
                if now-last>.05 or now-start>1.15:
                    raise RuntimeError("Sampling timeout")
                last = now
                if torque!=[0,0,1,0,0,0] or status:
                    raise RuntimeError("Unexpected torque or status")
                if any(abs(p-q)>2 for j,(p,q) in enumerate(zip(pos,START)) if j!=2):
                    raise RuntimeError("Other joint moved")
                if pos[2]>START[2]+1 or pos[2]<target-2:
                    raise RuntimeError("Unexpected elbow direction or overshoot")
                if START[2]-pos[2]>=3:
                    return "motion_detected"
                if now-begin >= (.08 if gap==0 else .16):
                    break
                time.sleep(.005)
        return "no_clear_motion"
    finally:
        bus.write("Torque_Enable",JOINT,0,normalize=False,num_retry=3)
        check_passive(bus)
        record["all_off"] = True
        time.sleep(.35)
        record["after"] = snapshot(bus)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--supervised-elbow-response",action="store_true",required=True)
    parser.parse_args()
    check_devices()
    bus = make_bus()
    with positions(bus), LOG.open("x") as file:
        result = dict(time=datetime.now().isoformat(),all_off=False)
        try:
            result["result"] = run_probe(bus,result)
        except BaseException as exc:
            result["error"] = repr(exc)
            raise
        finally:
            json.dump(result,file,indent=2,allow_nan=False)
            print(LOG,result.get("result"),result.get("attempted"),result["all_off"])


if __name__=="__main__":
    main()
