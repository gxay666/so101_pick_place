"""Evaluate local ACT checkpoints on recorded observations without driving hardware."""
import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from torchcodec.decoders import VideoDecoder

from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors

OUTPUTS = Path(__file__).resolve().parents[1] / "outputs"


def observations(root, table, idx, val):
    eps = pq.read_table(root / "meta/episodes").sort_by("episode_index").to_pylist()
    obs = {"observation.state": torch.tensor(table["observation.state"].to_pylist())[idx]}
    for cam in ("top", "wrist"):
        name = "observation.images." + cam
        key = "videos/" + name
        images = torch.empty(len(idx), 3, 480, 640, dtype=torch.uint8)
        pos = 0
        for i in val:
            ep = eps[i]
            video = root / key / f"chunk-{ep[key+'/chunk_index']:03d}/file-{ep[key+'/file_index']:03d}.mp4"
            decoder = VideoDecoder(str(video), num_ffmpeg_threads=4)
            start = round(ep[key + "/from_timestamp"] * 30)
            n = ep["length"]
            assert idx[pos] == ep["dataset_from_index"] and idx[pos+n-1]+1 == ep["dataset_to_index"]
            images[pos:pos+n] = decoder[start:start+n]
            pos += n
        assert pos == len(idx)
        obs[name] = images
    return obs


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, choices=(20, 50), default=20)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--baseline", action="store_true", help="Compare the first run's 2500-step model on all 10 validation episodes")
    group.add_argument("--steps", nargs="+", type=int, help="Check selected training steps and write a separate report")
    args = parser.parse_args()
    size = 20 if args.baseline else args.size
    run = OUTPUTS / "train" / f"so101_act_{size}"
    checkpoints = run / "checkpoints"
    val = list(range(4, size, 5))
    cfg = json.loads((checkpoints / "last/pretrained_model/train_config.json").read_text())
    dataset = cfg["dataset"]
    assert dataset["episodes"][-len(val):] == val and dataset["eval_split"] == .2
    root = Path(dataset["root"])
    if args.baseline:
        root = OUTPUTS / "so101/pick_place_50_act"
        val = list(range(4, 50, 5))
    table = pq.read_table(root / "data").sort_by("index")
    ids = table["episode_index"].to_numpy()
    idx = np.flatnonzero(np.isin(ids, val))
    obs = observations(root, table, idx, val)
    actions = torch.tensor(table["action"].to_pylist())
    step = torch.arange(100)[None, :]
    indices = (torch.tensor(idx)[:, None] + step).clamp_max(len(ids)-1)
    valid = (torch.tensor(ids)[indices] == torch.tensor(ids[idx])[:, None]) & (torch.tensor(idx)[:, None]+step < len(ids))
    target = actions[indices]
    report = {}
    common = torch.tensor(ids[idx] < 20)
    folders = [checkpoints / "002500"] if args.baseline else sorted(checkpoints.glob("[0-9]*"))
    if args.steps:
        folders = [checkpoints / f"{step:06d}" for step in args.steps]
    for folder in folders:
        path = folder / "pretrained_model"
        policy = ACTPolicy.from_pretrained(path, local_files_only=True, strict=True).eval()
        pre, post = make_pre_post_processors(policy.config, pretrained_path=path)
        outputs, errors = [], []
        for i in range(0, len(idx), 8):
            sl = slice(i, i+8)
            batch = {k: v[sl].cuda().float()/255 if v.dtype == torch.uint8 else v[sl] for k,v in obs.items()}
            batch["action"] = target[sl]
            batch = pre(batch)
            pred = policy.predict_action_chunk(batch)
            assert pred.shape == batch["action"].shape
            errors.append((pred - batch["action"]).abs().cpu())
            outputs.append(post(pred).cpu())
        out = torch.cat(outputs)
        assert torch.isfinite(out).all() and out.shape == target.shape
        err = (out-target).abs()
        grip = out[:, 0, 5]
        report[folder.name] = dict(
            chunk_normalized_mae=torch.cat(errors)[valid].mean().item(),
            chunk_mae=err[valid].mean(0).tolist(),
            common_first_mae=err[common, 0].mean(0).tolist(),
            new_first_mae=err[~common, 0].mean(0).tolist() if (~common).any() else None,
            first_mae=err[:,0].mean(0).tolist(),
            first_max=err[:,0].amax(0).tolist(),
            first_gripper_negative=int((grip<0).sum()),
            first_gripper_min=grip.min().item(),
            first_gripper_max=grip.max().item(),
            first_gripper_above_100=int((grip > 100).sum()),
            episode_first_mae={
                str(ep): err[torch.tensor(ids[idx] == ep), 0].mean(0).tolist() for ep in val
            },
        )
        print(folder.name, report[folder.name]["chunk_normalized_mae"], flush=True)
        del policy
    best = min(report, key=lambda k: report[k]["chunk_normalized_mae"])
    result = dict(dataset=root.name, model=run.name, episodes=val, frames=len(idx), valid_targets=int(valid.sum()),
                  best=best, checkpoints=report)
    filename = "baseline_on_50.json" if args.baseline else "offline_check.json"
    if args.steps:
        filename = "offline_check_" + "_".join(map(str, args.steps)) + ".json"
    (run / filename).write_text(json.dumps(result, indent=2, allow_nan=False))
    print(best, report[best])


if __name__ == "__main__":
    main()
