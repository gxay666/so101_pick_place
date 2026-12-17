"""Export ACT predictions from recorded inputs only. No motors, cameras or network required."""
import json
import time

import numpy as np
import pyarrow.parquet as pq
import torch

from so101_act_replay import RELATIVE_RUN, VAL, run_parser
from so101_check_act import ACTPolicy, OUTPUTS, make_pre_post_processors, observations


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    args = run_parser().parse_args()
    root = OUTPUTS / "so101/pick_place_50_act"
    table = pq.read_table(root / "data").sort_by("index")
    idx = np.flatnonzero(np.isin(table["episode_index"].to_numpy(), VAL))
    obs = observations(root, table, idx, VAL)
    for step in args.steps:
        export(args.run, step, obs, idx)


def export(run, step, obs, idx):
    model = run / f"checkpoints/{step:06d}/pretrained_model"
    cache = run / f"predictions_{step:06d}.npz"
    cfg = json.loads((model / "train_config.json").read_text())["dataset"]
    if cfg["episodes"] != sorted(range(50), key=lambda i: i in VAL) or cfg["eval_split"] != 0.2:
        raise ValueError("Unexpected validation split")
    policy = ACTPolicy.from_pretrained(model, local_files_only=True, strict=True).eval()
    if policy.config.use_relative_actions != (run == RELATIVE_RUN):
        raise ValueError("Checkpoint action representation does not match the run")
    pre, post = make_pre_post_processors(policy.config, pretrained_path=model)

    def infer(sl):
        batch = {k: v[sl].cuda().float()/255 if v.dtype == torch.uint8 else v[sl] for k,v in obs.items()}
        return post(policy.predict_action_chunk(pre(batch))).cpu()

    # Time one observation at a time, including host-device transfers but excluding capture.
    for _ in range(5):
        infer(slice(0, 1))
    times = []
    for i in np.linspace(0, len(idx)-1, 100, dtype=int):
        torch.cuda.synchronize()
        start = time.perf_counter()
        infer(slice(i, i+1))
        torch.cuda.synchronize()
        times.append(1000 * (time.perf_counter() - start))
    print("single frame inference ms p50/p95:", np.percentile(times, [50,95]), flush=True)
    pred = torch.cat([infer(slice(i,i+8)) for i in range(0,len(idx),8)]).numpy()
    if pred.shape != (len(idx),100,6) or not np.isfinite(pred).all():
        raise ValueError("Invalid ACT output")
    np.savez(cache, chunks=pred, indices=idx, inference_ms=times)
    print(cache, pred.shape)


if __name__ == "__main__":
    main()
