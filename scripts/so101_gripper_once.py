"""Supervised single empty gripper check. Arm axes remain unpowered."""
import argparse
from datetime import datetime
import json
import time

from so101_act_preview import ROOT, check_passive, check_devices, make_bus, positions
from so101_arm_hold import stable_pose
from so101_elbow_probe import read_raw
from so101_passive_snapshot import snapshot

LOG=ROOT/"outputs/preview/grip_once_20261213_1130.json"
JOINT="gripper"


def check(bus,record):
    raw=record["before"]["raw"]
    ref=raw["Present_Position"]
    cal=bus.calibration[JOINT]
    if (cal.id,cal.drive_mode,cal.range_min,cal.range_max)!=(6,0,1754,3183):
        raise RuntimeError("Gripper calibration changed")
    if (any(raw["Status"]) or any(raw["Operating_Mode"]) or raw["Lock"]!=[1]*6
            or raw["Torque_Limit"][5]>500 or raw["Goal_Position"][5]!=0
            or raw["Goal_Position"][:5]!=ref[:5]):
        raise RuntimeError("Unexpected registers")
    stable_pose(bus,ref)
    start=ref[5]
    record["samples"]=[]
    last=begin=time.monotonic()
    try:
        for gap in [*range(0,121,10),*range(110,-1,-10)]:
            if time.monotonic()-last>.05 or time.monotonic()-begin>2.5:
                raise RuntimeError("Timeout before command")
            target=start+gap
            record["attempted"]=target
            bus.write("Goal_Position",JOINT,target,normalize=False)
            if bus.read("Goal_Position",JOINT,normalize=False)!=target:
                raise RuntimeError("Goal mismatch")
            t=time.monotonic()
            while True:
                torque=read_raw(bus,"Torque_Enable")
                status=read_raw(bus,"Status")
                current=bus.read("Present_Current",JOINT,normalize=False)
                pos=read_raw(bus,"Present_Position")
                now=time.monotonic()
                record["samples"].append(dict(seconds=now-begin,position=pos,goal=target,
                                              torque=torque,current=current,status=status))
                if now-last>.05 or now-begin>2.5:
                    raise RuntimeError("Timing failure")
                last=now
                if any(status) or torque!=[0]*5+[1]:
                    raise RuntimeError("Torque or fault")
                if any(abs(x-y)>2 for x,y in zip(pos[:5],ref[:5],strict=True)):
                    raise RuntimeError("Arm moved")
                if not start-3<=pos[5]<=1896 or abs(pos[5]-target)>45:
                    raise RuntimeError("Gripper tracking failure")
                if now-t>=(.16 if gap in (0,120) else .06):
                    break
                time.sleep(.004)
            if gap==120 and pos[5]-start<80:
                raise RuntimeError("Opening not confirmed")
        return "closed_near_start" if abs(pos[5]-start)<=12 else "residual_gap"
    finally:
        bus.write("Torque_Enable",JOINT,0,normalize=False,num_retry=3)
        check_passive(bus)
        record["all_off"]=True
        time.sleep(.35)
        record["after"]=snapshot(bus)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--supervised-empty-grip",action="store_true",required=True)
    parser.parse_args()
    check_devices()
    bus=make_bus()
    with positions(bus),LOG.open("x") as f:
        record=dict(time=datetime.now().isoformat(),all_off=False)
        try:
            record["before"]=snapshot(bus)
            record["result"]=check(bus,record)
        except BaseException as exc:
            record["error"]=repr(exc)
            raise
        finally:
            json.dump(record,f,indent=2,allow_nan=False)
            print(LOG,record.get("result"),record.get("attempted"),record["all_off"])


if __name__=="__main__":
    main()
