"""One supervised elbow/wrist round trip at the verified pose. No gripper writes."""
import argparse
from contextlib import ExitStack
from datetime import datetime
import json
import time

import numpy as np

from so101_act_preview import ROOT, check_devices, make_bus, positions, check_passive
from so101_arm_hold import ARM, off
from so101_calibrated_range import calibrated_range, margins
from so101_elbow_probe import read_raw
from so101_passive_snapshot import snapshot
from so101_short_loop import direction_reader

LOG=ROOT/"outputs/preview/pair_20261213_1519.json"
REF=np.array([2073,832,3025,2871,2030,1776])
CAP=np.array([56,22])
LIMIT=np.array([45,32])


def validate(result,now):
    stamp,delta=result
    x=np.asarray(delta)
    if x.shape!=(4,5) or not np.isfinite(x).all() or not 0<=now-stamp<=.10:
        raise ValueError("Invalid or stale prediction")
    if (x[1:,2:4]>=0).any():
        raise ValueError("Direction conflict")


def advance(origin,goal,pos,back):
    distance=origin-pos
    used=origin-goal
    if ((used<0).any() or (used>CAP).any() or (abs(pos-goal)>LIMIT).any()
            or (distance>CAP+2).any() or (distance<[-1,-8]).any()):
        raise ValueError("Outside pair envelope")
    if not back:
        # Fixed-origin, tapered steps, never integrate an unlimited relative target.
        step=np.minimum(np.array([5,2]),np.minimum(used+1,CAP-used))
        step=np.minimum(step,np.maximum(1,(CAP-used+1)//2))
        nxt=np.maximum(goal-step,pos-LIMIT)
        if (distance>=[30,20]).any() or (nxt>goal).any() or np.array_equal(nxt,goal):
            back=True
        else:
            return nxt,False
    return np.minimum.reduce((origin,goal+[3,2],pos+LIMIT)),True


def run(bus,read,submit,rec):
    before=rec["before"]["raw"]
    ref=np.asarray(before["Present_Position"])
    if (any(before["Status"]) or any(before["Operating_Mode"]) or before["Lock"]!=[1]*6
            or before["Goal_Position"]!=[2073,832,3025,2871,2030,0]
            or (abs(ref-REF)>1).any() or (abs(ref[:5]-before["Goal_Position"][:5])>2).any()):
        raise RuntimeError("Unexpected starting registers")
    cal=calibrated_range(bus.calibration)
    for i in range(14):
        check_passive(bus)
        state=read()
        if min(margins(state,cal)[:5])<.3 or read_raw(bus,"Present_Position")!=ref.tolist():
            raise RuntimeError("Unstable pose")
        result=submit(state).result(timeout=3)
        if i>=4:
            validate(result,time.perf_counter())
            rec["votes"].append(result[1])
    check_passive(bus)
    if read_raw(bus,"Present_Position")!=ref.tolist():
        raise RuntimeError("Changed pose")
    validate(result,time.perf_counter())
    origin=ref[2:4]
    goal=origin.copy()
    back=False
    departed=False
    future=None
    start=last=command=time.perf_counter()
    diag=start-1
    try:
        bus.sync_write("Goal_Position",dict(zip(ARM,ref[:5].tolist())),normalize=False)
        while True:
            if command>=last:
                expected=ref.tolist()
                expected[2:4]=goal.tolist()
                expected[-1]=0
                actual=read_raw(bus,"Goal_Position")
                rec.setdefault("readbacks",[]).append(dict(expected=expected,actual=actual))
                if actual!=expected:
                    raise RuntimeError("Target not acknowledged")
            tick=time.perf_counter()
            if tick-diag>=.10:
                torque=read_raw(bus,"Torque_Enable")
                status=read_raw(bus,"Status")
                current=read_raw(bus,"Present_Current")
                rec.setdefault("diagnostics",[]).append(dict(t=tick-start,torque=torque,status=status,current=current))
                diag=tick
                if torque!=[1]*5+[0] or any(status):
                    raise RuntimeError("Torque or status mismatch")
            pos=np.asarray(read_raw(bus,"Present_Position"))
            now=time.perf_counter()
            rec["samples"].append(dict(t=now-start,position=pos.tolist(),goal=goal.tolist(),
                returning=back,torque=torque,status=status,current=current,diag_age=now-diag))
            if now-last>.10 or now-diag>.18 or now-start>4.5:
                raise RuntimeError("Monitor timeout")
            last=now
            if (abs(pos-ref)[[0,1,4,5]]>8).any():
                raise RuntimeError("Held axis drift")
            if any(not bus.calibration[name].range_min<pos[j]<bus.calibration[name].range_max
                   for j,name in enumerate(ARM)):
                raise RuntimeError("Calibration boundary")
            # Require both joints outside their return tolerances simultaneously.
            if not back and (origin-pos[2:4]>[3,8]).all():
                departed=True
            candidate,back=advance(origin,goal,pos[2:4],back)
            ready=False
            if back:
                if np.array_equal(origin,goal):
                    if now-command>=.20:
                        if (abs(pos[2:4]-origin)>[3,8]).any():
                            return "return_error"
                        return "returned" if departed else "departure_unconfirmed"
                else:
                    ready=now-command>=.05
            elif future is None:
                submitted=now
                future=submit(read())
            elif now-submitted>.10:
                raise RuntimeError("Inference timeout")
            elif future.done():
                result=future.result()
                validate(result,time.perf_counter())
                rec["votes"].append(result[1])
                future=None
                ready=now-command>=.05
            if ready:
                if any(not bus.calibration[name].range_min<value<bus.calibration[name].range_max
                       for name,value in zip(ARM[2:4],candidate,strict=True)):
                    raise RuntimeError("Target outside calibration")
                if time.perf_counter()-now>.01:
                    raise RuntimeError("Late command")
                bus.sync_write("Goal_Position",dict(zip(ARM[2:4],candidate.tolist())),normalize=False)
                command=time.perf_counter()
                goal=candidate
            time.sleep(.002)
    finally:
        off(bus)
        rec["all_off"]=True
        time.sleep(.35)
        rec["after"]=snapshot(bus)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--supervised-pair-once",action="store_true",required=True)
    parser.parse_args()
    check_devices()
    with ExitStack() as stack:
        bus=make_bus()
        read=stack.enter_context(positions(bus))
        check_passive(bus)
        submit=direction_reader(stack,arm_offsets=True)
        record=dict(time=datetime.now().isoformat(),all_off=False,samples=[],votes=[])
        with LOG.open("x") as f:
            try:
                record["before"]=snapshot(bus)
                record["result"]=run(bus,read,submit,record)
            except BaseException as exc:
                record["error"]=repr(exc)
                raise
            finally:
                json.dump(record,f,indent=2,allow_nan=False)
                print(LOG,record.get("result"),record["all_off"],flush=True)


if __name__=="__main__":
    main()
