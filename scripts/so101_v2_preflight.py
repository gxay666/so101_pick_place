"""Passive snapshots of both calibrated buses and two cameras. Never enable torque."""
from contextlib import ExitStack
from datetime import datetime
import json
from pathlib import Path
import subprocess
import time

import cv2
import numpy as np
from lerobot.motors import MotorCalibration
from lerobot.utils.constants import HF_LEROBOT_CALIBRATION

from so101_act_preview import (Motor, MotorNormMode, SerialMotorsBus, positions, bridge,
    OpenCVCamera, OpenCVCameraConfig, ZMQCamera, ZMQCameraConfig)
from so101_calibrated_range import AXES, CAL_PATH, calibrated_range, margins
from so101_passive_snapshot import snapshot
from so101_short_loop import fresh_pair
from so101_v2 import ROOT, LEADER, FOLLOWER, WRIST


def check_arm(port, path):
    if subprocess.run(["fuser", str(Path(port).resolve())], capture_output=True).returncode != 1:
        raise RuntimeError(f"Serial port busy or missing: {port}")
    config = json.loads(path.read_text())
    cal = {name: MotorCalibration(**v) for name,v in config.items()}
    low, high = calibrated_range(cal)
    motors = {k: Motor(cal[k].id, "sts3215", MotorNormMode.RANGE_0_100 if k=="gripper"
                       else MotorNormMode.DEGREES) for k in AXES}
    bus = SerialMotorsBus(port=port, motors=motors, calibration=cal)
    bus.default_timeout = 150
    with positions(bus) as read:
        result = snapshot(bus)
        state = read()
    raw = result["raw"]
    outside = [k for k,x in zip(AXES,raw["Present_Position"],strict=True)
               if not cal[k].range_min <= x <= cal[k].range_max]
    result.update(state=state.tolist(), outside=outside, calibration=config,
                  margin=margins(state,(low,high)).tolist(), low=low.tolist(), high=high.tolist())
    return result


def check_images(path):
    if subprocess.run(["fuser", str(Path(WRIST).resolve())],capture_output=True).returncode != 1:
        raise RuntimeError("Wrist camera missing or busy")
    with ExitStack() as stack:
        stack.enter_context(bridge())
        top = ZMQCamera(ZMQCameraConfig(server_address="127.0.0.1", camera_name="top",
                                       width=640, height=480, fps=30, timeout_ms=1500))
        top.connect(warmup=False)
        stack.callback(top.disconnect)
        top.async_read(timeout_ms=12000)
        wrist = OpenCVCamera(OpenCVCameraConfig(index_or_path=Path(WRIST), width=640,
                                               height=480, fps=30, fourcc="MJPG"))
        wrist.connect()
        stack.callback(wrist.disconnect)
        last, ages, skew = [0.,0.], [], []
        for _ in range(60):
            frames, stamps = fresh_pair(top,wrist,last)
            ages.append(time.perf_counter()-min(stamps))
            skew.append(abs(stamps[0]-stamps[1]))
        for k, rgb in frames.items():
            if rgb.shape != (480,640,3) or not cv2.imwrite(f"{path}_{k}.png",cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)):
                raise RuntimeError(f"Invalid {k} frame or write failure")
    return dict(pairs=len(ages), max_age_ms=1000*max(ages), max_receive_skew_ms=1000*max(skew))


def main():
    path = ROOT/"outputs/preview"/datetime.now().strftime("v2_preflight_%Y%m%d_%H%M%S_%f")
    report = {}
    leader = HF_LEROBOT_CALIBRATION/"teleoperators/so_leader/so101_leader.json"
    for key, func, args in [("leader",check_arm,(LEADER,leader)),("follower",check_arm,(FOLLOWER,CAL_PATH)),
                            ("images",check_images,(path,))]:
        try:
            report[key] = func(*args)
        except Exception as exc:
            report[key] = dict(error=repr(exc))
        item = report[key]
        if "state" in item:
            print(key, "实测", np.round(item["state"], 2), "距各轴端点余量", np.round(item["margin"], 2))
            if min(item["margin"][1:3]) < 3:
                print("起点提示：肩或肘距校准端点不足 3°，建议换用有余量且可重复的姿态。")
        else:
            print(key, item, flush=True)
    if all("state" in report[k] for k in ("leader","follower")):
        m,f = report["leader"],report["follower"]
        report["initial_delta"] = np.subtract(m["state"],f["state"]).tolist()
        report["leader_in_follower_range"] = bool(np.all(margins(np.array(m["state"]),(np.array(f["low"]),np.array(f["high"])))>=0))
        print("初始差值",report["initial_delta"],"主臂是否在从臂范围",report["leader_in_follower_range"])
    with path.with_suffix(".json").open("x") as out:
        json.dump(report,out,indent=2,allow_nan=False)
    print(path)
    if any("error" in report[k] for k in ("leader","follower","images")) or any(
            report[k]["outside"] or any(report[k]["raw"]["Status"]) for k in ("leader","follower")
    ) or not report["leader_in_follower_range"]:
        raise SystemExit("只读检查发现异常，请先核对报告。")
    return report


if __name__ == "__main__":
    main()
