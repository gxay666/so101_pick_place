"""Offline only. Mixed inputs are sensitivity probes, not deployable camera feeds."""
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import pyarrow.parquet as pq
import torch
from torchcodec.decoders import VideoDecoder

from so101_act_preview import ROOT, ACTPolicy, make_pre_post_processors, prepare
from so101_calibrated_range import calibrated_range, load_calibration


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    path = Path(sys.argv[1])
    state = np.array(json.loads(path.read_text())['models']['11250']['median_state'], np.float32)
    live = {k: cv2.cvtColor(cv2.imread(str(path.with_suffix(""))+f"_{k}.png"),cv2.COLOR_BGR2RGB)
            for k in ("top","wrist")}
    root = ROOT/"outputs/so101/pick_place_50_act"
    run = ROOT/"outputs/train/so101_act_50_relative"
    episodes = pq.read_table(root/"meta/episodes").sort_by("episode_index").to_pylist()
    val = json.loads((run/"correction_011250.json").read_text())['validation_ids']
    with np.load(run/"corrected_011250.npz") as data:
        starts = data["state"][data["frames"]==0].astype(np.float32)
    model = run/"checkpoints/011250/pretrained_model"
    policy = ACTPolicy.from_pretrained(model,local_files_only=True,strict=True).eval()
    pre,post = make_pre_post_processors(policy.config,pretrained_path=model)
    lo,hi = calibrated_range(load_calibration())
    results = {}
    for i in val:
        ep = episodes[i]
        demo = {}
        for k in live:
            key = "videos/observation.images."+k
            file = root/key/f"chunk-{ep[key+'/chunk_index']:03d}/file-{ep[key+'/file_index']:03d}.mp4"
            frame = VideoDecoder(str(file),num_ffmpeg_threads=2)[round(ep[key+"/from_timestamp"]*30)]
            demo[k] = frame.permute(1,2,0).numpy()
        for name,images,s in [('recorded',demo,starts[i]),('both',demo,state),
            ('top',dict(live,top=demo['top']),state),('wrist',dict(live,wrist=demo['wrist']),state),
            ('live',live,state)]:
            y = post(policy.predict_action_chunk(pre(prepare(images,s.copy())))).cpu().numpy()[0,0]
            if not np.isfinite(y).all():
                raise ValueError("Invalid prediction")
            results.setdefault(name,[]).append(dict(episode=i,offset=(y-s).tolist(),
                outside=((y<lo)|(y>hi)).tolist(),away=bool(y[1]>s[1] and y[2]<s[2])))
    for key, rows in results.items():
        print(key,np.sum([r['outside'] for r in rows],0),np.median([r['offset'] for r in rows],0).round(2),sum(r['away'] for r in rows))
    path.with_suffix(".cameras.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
