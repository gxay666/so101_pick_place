"""One bounded, supervised five-arm-axis test. Only elbow can change goal. No grasp."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from datetime import datetime
import json
import time
import subprocess
from pathlib import Path

import numpy as np
import torch

from so101_act_preview import (ROOT, WRIST, ACTPolicy, make_pre_post_processors, prepare, bridge,
                               OpenCVCamera, OpenCVCameraConfig, ZMQCamera, ZMQCameraConfig,
                               check_devices, make_bus, positions, check_passive)
from so101_arm_hold import ARM, off
from so101_calibrated_range import AXES, calibrated_range, margins
from so101_elbow_probe import read_raw, JOINT
from so101_passive_snapshot import snapshot

LOG = ROOT/"outputs/preview/short_loop_20261213_1132.json"
REF = [2041,836,3026,2721,2029,1776]


def fresh_pair(top,wrist,last):
    """Refresh both snapshots after waiting. Never reuse a previously consumed frame."""
    until = time.perf_counter()+.120
    while time.perf_counter()<until:
        with top.frame_lock, wrist.frame_lock:
            stamps = (top.latest_timestamp,wrist.latest_timestamp)
            now = time.perf_counter()
            if all(t is not None and t>prev and 0<=now-t<=.060 for t,prev in zip(stamps,last,strict=True)):
                frames = {"top":top.latest_frame.copy(),"wrist":wrist.latest_frame.copy()}
                last[:] = stamps
                return frames,stamps
        time.sleep(.0008)
    raise TimeoutError("No fresh camera pair")


def direction_reader(stack, diagnostics=None, *, arm_offsets=False, shadow=False, full_chunk=False, observer=None):
    torch.set_num_threads(4)
    model = ROOT/"outputs/train/so101_act_50_relative/checkpoints/011250/pretrained_model"
    policy = ACTPolicy.from_pretrained(model, local_files_only=True, strict=True).eval()
    if not policy.config.use_relative_actions:
        raise ValueError("Wrong action representation")
    pre,post = make_pre_post_processors(policy.config,pretrained_path=model)
    stack.enter_context(bridge())
    top = ZMQCamera(ZMQCameraConfig(server_address="127.0.0.1",camera_name="top",
                                    width=640,height=480,fps=30,timeout_ms=1500))
    top.connect(warmup=False)
    stack.callback(top.disconnect)
    top.async_read(timeout_ms=12000)
    wrist = OpenCVCamera(OpenCVCameraConfig(index_or_path=WRIST,width=640,height=480,fps=30,fourcc="MJPG"))
    wrist.connect()
    stack.callback(wrist.disconnect)
    pool = stack.enter_context(ThreadPoolExecutor(max_workers=1))
    last = [0.,0.]

    @torch.inference_mode()
    def predict(state):
        requested = time.perf_counter()
        frames,timestamps = fresh_pair(top,wrist,last)
        ready = time.perf_counter()
        y = post(policy.predict_action_chunk(pre(prepare(frames,state)))).cpu().numpy()
        if y.shape!=(1,100,6) or not np.isfinite(y).all():
            raise ValueError("Invalid chunk")
        if diagnostics is not None:
            diagnostics.append(dict(wait_ms=(ready-requested)*1000,skew_ms=abs(timestamps[0]-timestamps[1])*1000,
                                    inference_ms=(time.perf_counter()-ready)*1000))
        if observer is not None:
            observer(frames, timestamps)
        if shadow:
            return min(timestamps),(y[0, :100 if full_chunk else 31, :]-state).tolist()
        if arm_offsets:
            return min(timestamps),(y[0,[0,20,25,30],:5]-state[:5]).tolist()
        return min(timestamps),(y[0,[20,25,30],2]-state[2]).tolist()
    def submit(state):
        return pool.submit(predict, state.copy())

    def observe():
        frames, stamps = fresh_pair(top, wrist, last)
        if observer is not None:
            observer(frames, stamps)
        return min(stamps)

    submit.observe = observe
    return submit


def gate(result,now):
    stamp,delta = result
    if not 0<=now-stamp<=.20:
        raise RuntimeError("Expired frame")
    if len(delta)!=3 or not np.isfinite(delta).all() or max(delta)>=0:
        raise RuntimeError("Direction not confirmed")


def short_goal(initial,prev,current):
    if not (3024<=initial<=3028 and initial-56<=prev<=initial and prev-2<=current<=initial+1):
        raise ValueError("Position outside short test")
    if abs(current-prev)>45:
        raise ValueError("Excess tracking error")
    if initial-current>=22:
        return None
    candidate = max(prev-5,initial-56,current-45)
    return candidate if candidate<prev else None


def roundtrip_goal(initial,prev,current,returning):
    if not (3024<=initial<=3028 and initial-90<=prev<=initial and
            initial-90<=current<=initial+1 and abs(current-prev)<=45):
        raise ValueError("Outside return envelope")
    if not returning and current<prev-2:
        raise ValueError("Overshoot")
    if not returning and initial-current<56:
        candidate = max(prev-5,initial-90,current-45)
        if candidate<prev:
            return candidate,False
    return min(initial,prev+3,current+45),True


def run(bus,read,submit,rec,roundtrip=False,allow_current_start=False):
    raw = rec["before"]["raw"]
    ref = raw["Present_Position"]
    if allow_current_start:
        if any(raw["Status"]) or any(raw["Operating_Mode"]) or raw["Lock"]!=[1]*6:
            raise RuntimeError("Start registers changed")
    else:
        expected = [2041,836,2971,2721,2029,1768] if roundtrip else REF[:5]+[1768]
        if (any(raw["Status"]) or any(raw["Operating_Mode"]) or raw["Lock"]!=[1]*6 or
                raw["Goal_Position"]!=expected or any(abs(x-y)>2 for x,y in zip(ref,REF,strict=True))):
            raise RuntimeError("Start registers changed")
    anchor = target = ref[2]
    if roundtrip:
        roundtrip_goal(anchor,target,anchor,False)
    else:
        short_goal(anchor,target,anchor)
    returning = False
    bounds=calibrated_range(bus.calibration)
    rec["votes"] = []
    rec["samples"] = []
    for i in range(14):
        check_passive(bus)
        state = read()
        if min(margins(state,bounds)[:5])<.3 or read_raw(bus,"Present_Position")!=ref:
            raise RuntimeError("Unstable start")
        result = submit(state).result(timeout=3.)
        if i>=4:
            gate(result,time.perf_counter())
            rec["votes"].append(result[1])
    check_passive(bus)
    if read_raw(bus,"Present_Position")!=ref:
        raise RuntimeError("Pose changed")
    gate(result,time.perf_counter())
    start = last = time.perf_counter()
    last_diag = start - .10
    command_time = start
    future = None
    torque = status = current = None
    try:
        bus.sync_write("Goal_Position",dict(zip(ARM,ref[:5],strict=True)),normalize=False)
        if read_raw(bus,"Goal_Position")!=ref[:5]+[raw["Goal_Position"][5]]:
            raise RuntimeError("Hold not acknowledged")
        while True:
            now_poll = time.perf_counter()
            if torque is None or now_poll - last_diag >= .10:
                torque = read_raw(bus,"Torque_Enable")
                status = read_raw(bus,"Status")
                current = read_raw(bus,"Present_Current")
                last_diag = now_poll
            pos = read_raw(bus,"Present_Position")
            now = time.perf_counter()
            rec["samples"].append(dict(t=now-start,position=pos,target=target,returning=returning,
                                       torque=torque,status=status,current=current))
            if now-last>.30 or now-start>(4.5 if roundtrip else 1.5):
                raise RuntimeError("Monitor timeout")
            last = now
            if torque!=[1]*5+[0] or any(status):
                raise RuntimeError("Torque or status changed")
            if any(abs(x-y)>8 for j,(x,y) in enumerate(zip(pos,ref,strict=True)) if j!=2):
                raise RuntimeError("Non-elbow drift")
            if roundtrip:
                candidate,returning = roundtrip_goal(anchor,target,pos[2],returning)
            else:
                candidate = short_goal(anchor,target,pos[2])
                if anchor-pos[2]>=22:
                    return "displacement_stop"
            ready = False
            if returning:
                # Once reversing, never issue another outward step or wait for inference.
                if target==anchor and now-command_time>=.15:
                    return "returned" if abs(anchor-pos[2])<=3 else "return_error"
                ready = target!=anchor and now-command_time>=.05
            elif future is None:
                submitted = time.perf_counter()
                future = submit(read())
            elif now-submitted>.20:
                raise RuntimeError("Inference timeout")
            elif future.done():
                result = future.result()
                gate(result,time.perf_counter())
                rec["votes"].append(result[1])
                future = None
                ready = now-command_time>=.05
            if ready:
                if candidate is None:
                    return "envelope_stop"
                if time.perf_counter()-now>.01:
                    raise RuntimeError("Late command")
                bus.write("Goal_Position",JOINT,candidate,normalize=False)
                if bus.read("Goal_Position",JOINT,normalize=False)!=candidate:
                    raise RuntimeError("Goal mismatch")
                target = candidate
                command_time = time.perf_counter()
            time.sleep(.002)
    finally:
        off(bus)
        rec["all_off"] = True
        time.sleep(.35)
        rec["after"] = snapshot(bus)


def main():
    parser = argparse.ArgumentParser()
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--supervised-short-loop",action="store_true")
    group.add_argument("--supervised-roundtrip",action="store_true")
    parser.add_argument("--current-start",action="store_true")
    args=parser.parse_args()
    rt=args.supervised_roundtrip
    log = ROOT/"outputs/preview"/datetime.now().strftime("roundtrip_%Y%m%d_%H%M%S.json") if rt else LOG
    check_devices()
    with ExitStack() as stack:
        submit = direction_reader(stack)
        bus = make_bus()
        if not Path(bus.port).is_char_device() or subprocess.run(["fuser",str(Path(bus.port).resolve())],
                                                              capture_output=True).returncode!=1:
            raise RuntimeError("Serial port unavailable")
        read = stack.enter_context(positions(bus))
        record = dict(time=datetime.now().isoformat(),all_off=False)
        with log.open("x") as f:
            try:
                record["before"] = snapshot(bus)
                record["result"] = run(bus,read,submit,record,rt,allow_current_start=args.current_start)
            except BaseException as exc:
                record["error"]=repr(exc)
                raise
            finally:
                json.dump(record,f,indent=2,allow_nan=False)
                print(log,record.get("result"),record["all_off"],flush=True)


if __name__=="__main__":
    main()
