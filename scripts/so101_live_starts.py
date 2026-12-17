"""Compare existing policies on identical passive observations. No control calls."""
from contextlib import ExitStack
from datetime import datetime
import json
import time

import cv2
import numpy as np
import torch

from so101_act_preview import (ROOT, WRIST, ACTPolicy, make_pre_post_processors, prepare,
    bridge, OpenCVCamera, OpenCVCameraConfig, ZMQCamera, ZMQCameraConfig,
    check_devices, make_bus, positions, check_passive)
from so101_calibrated_range import calibrated_range, load_calibration
from so101_passive_snapshot import snapshot
from so101_short_loop import fresh_pair
from so101_takeover_audit import summarize


def collect():
    check_devices()
    with ExitStack() as stack:
        bus = make_bus()
        read = stack.enter_context(positions(bus))
        before = snapshot(bus)
        stack.enter_context(bridge())
        top = ZMQCamera(ZMQCameraConfig(server_address="127.0.0.1", camera_name="top",
            width=640, height=480, fps=30, timeout_ms=1500))
        top.connect(warmup=False)
        stack.callback(top.disconnect)
        top.async_read(timeout_ms=12000)
        wrist = OpenCVCamera(OpenCVCameraConfig(index_or_path=WRIST, width=640,
            height=480, fps=30, fourcc="MJPG"))
        wrist.connect()
        stack.callback(wrist.disconnect)
        last, samples = [0., 0.], []
        for _ in range(32):
            check_passive(bus)
            state = read()
            images, stamps = fresh_pair(top, wrist, last)
            samples.append((state, images, time.perf_counter()-min(stamps)))
        after = snapshot(bus)
    return before, after, samples


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    before, after, samples = collect()
    path = ROOT/"outputs/preview"/datetime.now().strftime("live_starts_%Y%m%d_%H%M%S")
    print(path, flush=True)
    for name, rgb in samples[-1][1].items():
        cv2.imwrite(str(path)+f"_{name}.png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    states = np.stack([s for s,_,_ in samples])
    report = dict(before=before, after=after, state_span=np.ptp(states,0).tolist(),
                  max_age=max(age for _,_,age in samples), models={})
    bounds = calibrated_range(load_calibration())
    for step in (11250,8750,10000,12500,7500):
        model = ROOT/f"outputs/train/so101_act_50_relative/checkpoints/{step:06d}/pretrained_model"
        policy = ACTPolicy.from_pretrained(model,local_files_only=True,strict=True).eval()
        if not policy.config.use_relative_actions:
            raise ValueError("Unexpected policy")
        pre,post = make_pre_post_processors(policy.config,pretrained_path=model)
        frames = []
        for state,images,_ in samples:
            pred = post(policy.predict_action_chunk(pre(prepare(images,state.copy())))).cpu().numpy()
            frames.append(dict(state=state, chunk=pred[0,:31]-state))
        summary = summarize(frames,bounds)
        summary["first_targets"] = [(f["chunk"][0]+f["state"]).tolist() for f in frames]
        report["models"][step] = summary
        print(step,summary["first_outside"],summary["elbow_positive"],flush=True)
        path.with_suffix(".json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
        del policy,pre,post


if __name__ == "__main__":
    main()
