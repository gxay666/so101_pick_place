"""Compare camera inputs at a fixed logged pose. No serial connection."""
import argparse
import csv
import json
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from torchcodec.decoders import VideoDecoder

from so101_act_preview import (DATA, WRIST, ZMQCamera, ZMQCameraConfig, OpenCVCamera,
                               OpenCVCameraConfig, bridge)
from so101_act_replay import RELATIVE_RUN, VAL
from so101_calibrated_range import AXES, calibrated_range, load_calibration, margins
from so101_check_act import ACTPolicy, make_pre_post_processors


def capture():
    with ExitStack() as stack:
        stack.enter_context(bridge())
        top = ZMQCamera(ZMQCameraConfig(server_address="127.0.0.1", camera_name="top",
                                        width=640, height=480, fps=30, timeout_ms=1500))
        top.connect(warmup=False)
        stack.callback(top.disconnect)
        top.async_read(timeout_ms=12000)
        wrist = OpenCVCamera(OpenCVCameraConfig(index_or_path=WRIST,width=640,height=480,fps=30,fourcc="MJPG"))
        wrist.connect()
        stack.callback(wrist.disconnect)
        pairs = [[cam.async_read(timeout_ms=500).copy() for cam in (top,wrist)] for _ in VAL]
        return [torch.from_numpy(np.stack(images)).permute(0,3,1,2) for images in zip(*pairs)]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log",type=Path)
    log = parser.parse_args().log
    with log.open() as f:
        row = next(csv.DictReader(f))
    state = [float(row["state."+k]) for k in AXES]
    cal = calibrated_range(load_calibration())
    if (margins(state,cal)<0).any():
        raise ValueError("Invalid logged state")
    torch.set_num_threads(4)
    live = capture()
    eps = pq.read_table(DATA/"meta/episodes").sort_by("episode_index").to_pylist()
    ref = []
    names = ["observation.images.top","observation.images.wrist"]
    for name in names:
        key = "videos/"+name
        images = []
        for i in VAL:
            ep = eps[i]
            path = DATA/key/f"chunk-{ep[key+'/chunk_index']:03d}/file-{ep[key+'/file_index']:03d}.mp4"
            images.append(VideoDecoder(str(path),num_ffmpeg_threads=2)[round(ep[key+"/from_timestamp"]*30)])
        ref.append(torch.stack(images))
    model = RELATIVE_RUN/"checkpoints/011250/pretrained_model"
    policy = ACTPolicy.from_pretrained(model,local_files_only=True,strict=True).eval()
    pre,post = make_pre_post_processors(policy.config,pretrained_path=model)
    report = dict(log=log.name, state=state, references=VAL, axes=AXES)
    for label,top,wrist in (("reference",ref,ref),("live_top",live,ref),
                            ("live_wrist",ref,live),("both_live",live,live)):
        batch = {"observation.state":torch.tensor([state]*len(VAL)),
                 names[0]:top[0].cuda().float()/255, names[1]:wrist[1].cuda().float()/255}
        pred = post(policy.predict_action_chunk(pre(batch))[:,0]).cpu().numpy()
        margin = margins(pred,cal)
        report[label] = dict(predictions=pred.tolist(), outside=(margin<0).sum(0).tolist(),
                             mean_margin=margin.mean(0).tolist())
        print(label,report[label]["outside"],margin.mean(0)[1:3])
    with np.load(RELATIVE_RUN/"corrected_011250.npz") as a:
        starts = a["state"][a["frames"]==0]
        nearest = int(np.linalg.norm(starts[:,:5]-state[:5],axis=1).argmin())
        report["nearest_episode"] = nearest
        report["nearest_start"] = starts[nearest].tolist()
    for label, axes in (("shoulder",[1]), ("elbow",[2]), ("both",[1,2]), ("all",list(range(6)))):
        pose = np.array(state)
        pose[axes] = starts[nearest,axes]
        batch = {"observation.state":torch.tensor(np.tile(pose,(len(VAL),1)),dtype=torch.float32),
                 names[0]:live[0].cuda().float()/255, names[1]:live[1].cuda().float()/255}
        pred = post(policy.predict_action_chunk(pre(batch))[:,0]).cpu().numpy()
        margin = margins(pred,cal)
        report["synthetic_"+label] = dict(state=pose.tolist(), outside=(margin<0).sum(0).tolist(),
                                         min_margin=margin.min(0).tolist(), mean_margin=margin.mean(0).tolist())
        print(label, (margin<0).sum(0),margin.mean(0)[1:3])
    with log.with_suffix(".pose_views.json").open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)


if __name__ == "__main__":
    main()
