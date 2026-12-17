"""Offline diagnostic. Alter state inputs while holding two saved images fixed.
Results are not observations at the simulated poses and must not drive motors.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from so101_act_preview import ROOT, ACTPolicy, make_pre_post_processors, prepare
from so101_calibrated_range import calibrated_range, load_calibration


@torch.inference_mode()
def main():
    path = Path(sys.argv[1])
    torch.set_num_threads(4)
    run = ROOT / "outputs/train/so101_act_50_relative"
    state = np.asarray(json.loads(path.read_text())["models"]["11250"]["median_state"], np.float32)
    images = {k:cv2.cvtColor(cv2.imread(str(path.with_suffix(""))+f"_{k}.png"),cv2.COLOR_BGR2RGB)
              for k in ("top","wrist")}
    with np.load(run/"corrected_011250.npz") as data:
        starts = data["state"][data["frames"]==0].astype(np.float32)
    grid = np.array([[a,b] for a in (0,1,2,3,4,5) for b in (0,-1,-2,-3,-4,-5,-6,-7,-8,-9,-10)])
    altered = np.tile(state, (len(grid),1))
    altered[:,1:3] += grid
    model = run/"checkpoints/011250/pretrained_model"
    policy = ACTPolicy.from_pretrained(model,local_files_only=True,strict=True).eval()
    pre,post = make_pre_post_processors(policy.config,pretrained_path=model)
    bounds = calibrated_range(load_calibration())
    report = dict(source=path.name, fixed_images=True, current=state.tolist(),
                  demo_min=starts.min(0).tolist(),demo_max=starts.max(0).tolist())
    for key,states in (("shoulder_elbow",altered),("demo_start",starts)):
        records = []
        for x in states:
            y = post(policy.predict_action_chunk(pre(prepare(images,x.copy())))).cpu().numpy()[0,0]
            if not np.isfinite(y).all():
                raise ValueError("Invalid ACT prediction")
            valid = (y >= bounds[0]) & (y <= bounds[1])
            records.append(dict(state=x.tolist(), first=y.tolist(),arm=bool(valid[:5].all()),
                all_axes=bool(valid.all()), away=bool(y[1]>x[1] and y[2]<x[2])))
        report[key] = records
        print(key,len(records),sum(r['arm'] for r in records),sum(r['all_axes'] for r in records),
              sum(r['away'] and r['arm'] for r in records),sum(r['away'] and r['all_axes'] for r in records))
    path.with_suffix(".sensitivity.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
