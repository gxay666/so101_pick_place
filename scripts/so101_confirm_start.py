"""One supervised elbow trial. ACT provides only a direction check before torque."""
import argparse
import csv
from datetime import datetime
import json
import time

import numpy as np

from so101_act_preview import ROOT, check_devices, make_bus, positions, check_passive, preview
from so101_calibrated_range import AXES, calibrated_range, margins
from so101_elbow_limits import verify_direction, next_goal
from so101_elbow_probe import JOINT, read_raw
from so101_passive_snapshot import snapshot


FOLDER = ROOT/"outputs/preview"
LOG = FOLDER/"elbow_start_20261213_1125.json"
REFERENCE = [2040,836,3029,2721,2029,1768]


def validate_csv(path):
    with path.open() as f:
        rows = list(csv.DictReader(f))[-10:]
    state = np.array([[float(r["state."+k]) for k in AXES] for r in rows])
    future = np.array([[float(r[f"elbow_{j}"]) for j in (20,25,30)] for r in rows])
    verify_direction(state,future-state[:,2,None],[float(r["seconds"]) for r in rows])
    return state[-1]


def attempt(bus,record):
    ref = record["before"]["raw"]["Present_Position"]
    anchor = target = ref[2]
    if any(abs(a-b)>2 for a,b in zip(ref,REFERENCE,strict=True)):
        raise RuntimeError("Start pose changed")
    next_goal(anchor,anchor,anchor)
    check_passive(bus)
    if read_raw(bus,"Present_Position")!=ref:
        raise RuntimeError("Unstable pose")
    record["samples"] = []
    start = last = time.monotonic()
    try:
        for _ in range(15):
            if time.monotonic()-last>.04 or time.monotonic()-start>.95:
                raise RuntimeError("Timeout before write")
            record["attempted"] = target
            bus.write("Goal_Position",JOINT,target,normalize=False)
            if bus.read("Goal_Position",JOINT,normalize=False)!=target:
                raise RuntimeError("Goal mismatch")
            begin = time.monotonic()
            while True:
                torque = read_raw(bus,"Torque_Enable")
                status = bus.read("Status",JOINT,normalize=False)
                current = bus.read("Present_Current",JOINT,normalize=False)
                load = bus.read("Present_Load",JOINT,normalize=False)
                pos = read_raw(bus,"Present_Position")
                now = time.monotonic()
                record["samples"].append(dict(seconds=now-start,goal=target,position=pos,
                    status=status,current=current,load=load,torque=torque))
                if now-last>.04 or now-start>1.0:
                    raise RuntimeError("Timing failure")
                last = now
                if torque!=[0,0,1,0,0,0] or status:
                    raise RuntimeError("Torque or alarm")
                if any(abs(x-y)>2 for i,(x,y) in enumerate(zip(pos,ref,strict=True)) if i!=2):
                    raise RuntimeError("Other axis moved")
                goal = next_goal(anchor,target,pos[2])
                if anchor-pos[2]>=11:
                    return "threshold"
                if now-begin>=.05:
                    if goal is None:
                        return "limited"
                    target = goal
                    break
                time.sleep(.004)
        return "step_limit"
    finally:
        bus.write("Torque_Enable",JOINT,0,normalize=False,num_retry=3)
        check_passive(bus)
        record["all_off"] = True
        time.sleep(.35)
        record["after"] = snapshot(bus)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--one-supervised-trial",action="store_true",required=True)
    parser.parse_args()
    if LOG.exists():
        raise FileExistsError(LOG)
    pattern = "act_relative_passive_start_011250_*.csv"
    old = set(FOLDER.glob(pattern))
    preview(2,False,relative=True,step=11250,passive=True,start_probe=True)
    path, = set(FOLDER.glob(pattern))-old
    ref = validate_csv(path)
    check_devices()
    bus = make_bus()
    with positions(bus) as read, LOG.open("x") as f:
        r = dict(time=datetime.now().isoformat(),evidence=path.name,all_off=False)
        try:
            before = r["before"] = snapshot(bus)
            raw = before["raw"]
            c = bus.calibration[JOINT]
            if (c.id,c.drive_mode,c.range_min,c.range_max)!=(3,0,824,3032):
                raise RuntimeError("Calibration changed")
            if (any(raw["Status"]) or any(raw["Operating_Mode"]) or raw["Lock"]!=[1]*6
                    or raw["Goal_Position"]!=[0,0,3001,0,0,0]):
                raise RuntimeError("Registers changed")
            bounds = calibrated_range(bus.calibration)
            for _ in range(5):
                state = read()
                if abs(state-ref).max()>.1 or (margins(state,bounds)<0).any():
                    raise RuntimeError("Evidence mismatch")
                time.sleep(.02)
            if not 0<=time.time()-path.stat().st_mtime<=4:
                raise RuntimeError("Expired direction evidence")
            r["result"] = attempt(bus,r)
        except BaseException as exc:
            r["error"] = repr(exc)
            raise
        finally:
            json.dump(r,f,indent=2,allow_nan=False)
            print(LOG,r.get("result"),r.get("attempted"),r["all_off"])


if __name__=="__main__":
    main()
