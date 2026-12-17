"""Read-only elbow departure diagnostic. Never send chunk targets to a motor."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from torchcodec.decoders import VideoDecoder

from so101_act_replay import RELATIVE_RUN, VAL
from so101_calibrated_range import calibrated_range, load_calibration
from so101_check_act import ACTPolicy, make_pre_post_processors, OUTPUTS


def describe(delta):
    return {str(k):dict(decreasing=int((delta[:,k]<0).sum()),
                        min_median_max=np.percentile(delta[:,k],[0,50,100]).tolist())
            for k in (0,10,15,20,25,30)}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("log",type=Path)
    path = parser.parse_args().log
    torch.set_num_threads(4)
    root = OUTPUTS/"so101/pick_place_50_act"
    eps = pq.read_table(root/"meta/episodes").sort_by("episode_index").to_pylist()
    with np.load(RELATIVE_RUN/"corrected_011250.npz") as a:
        ids,state = a["ids"],a["state"]
        starts = state[a["frames"]==0]
    observed = []
    for i in range(50):
        dx = state[ids==i,2]-starts[i,2]
        observed.append(float(dx[np.flatnonzero(abs(dx)>=2)[0]]))
    batch = {"observation.state":torch.tensor(starts,dtype=torch.float32)}
    for name in ("observation.images.top","observation.images.wrist"):
        key = "videos/"+name
        images = []
        for ep in eps:
            video = root/key/f"chunk-{ep[key+'/chunk_index']:03d}/file-{ep[key+'/file_index']:03d}.mp4"
            images.append(VideoDecoder(str(video),num_ffmpeg_threads=2)[round(ep[key+"/from_timestamp"]*30)])
        batch[name] = torch.stack(images)
    model = RELATIVE_RUN/"checkpoints/011250/pretrained_model"
    policy = ACTPolicy.from_pretrained(model,local_files_only=True,strict=True).eval()
    pre,post = make_pre_post_processors(policy.config,pretrained_path=model)
    blocks = []
    for i in range(0,50,5):
        z = {k:v[i:i+5].cuda().float()/255 if v.dtype==torch.uint8 else v[i:i+5] for k,v in batch.items()}
        blocks.append(post(policy.predict_action_chunk(pre(z))).cpu().numpy())
    delta = np.concatenate(blocks)[:,:,2]-starts[:,2,None]
    with path.open() as f:
        rows = list(csv.DictReader(f))
    angle = np.array([float(r["state.elbow_flex"]) for r in rows])
    live = np.array([[float(r["pred.elbow_flex"])]+[float(r[f"elbow_{k}"]) for k in range(1,31)]
                     for r in rows])-angle[:,None]
    cal = calibrated_range(load_calibration())
    # Independent scenarios anchored at a single fixed pose, never accumulated.
    target = angle[0]-.5
    report = dict(source=path.name,observed_decreasing=sum(x<0 for x in observed),
                  train=describe(np.delete(delta,VAL,axis=0)),validation=describe(delta[VAL]),
                  live=describe(live),frames=len(rows),elbow_span=float(np.ptp(angle)),
                  initial=float(angle[0]),hypothetical_target=float(target),
                  upper_margin=float(cal[1][2]-target),max_dt_ms=float(np.diff([float(r["seconds"]) for r in rows]).max()*1000))
    path.with_suffix(".direction.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    for name in ("train","validation","live"):
        print(name,report[name]["0"],report[name]["20"])
    print(report["observed_decreasing"],report["upper_margin"],report["max_dt_ms"])


if __name__ == "__main__":
    main()
