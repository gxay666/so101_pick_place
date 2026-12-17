"""Cache first-step ACT targets from the 50 recorded episodes, one episode at a time."""
import numpy as np
import pyarrow.parquet as pq
import torch

from so101_act_replay import OUTPUTS, RELATIVE_RUN
from so101_check_act import ACTPolicy, make_pre_post_processors, observations

CACHE = RELATIVE_RUN / "first50_011250.npz"
ROOT = OUTPUTS / "so101/pick_place_50_act"


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    model = RELATIVE_RUN / "checkpoints/011250/pretrained_model"
    policy = ACTPolicy.from_pretrained(model, local_files_only=True, strict=True).eval()
    if not policy.config.use_relative_actions:
        raise ValueError("Expected relative ACT")
    pre, post = make_pre_post_processors(policy.config, pretrained_path=model)
    table = pq.read_table(ROOT / "data").sort_by("index")
    ids = table["episode_index"].to_numpy()
    predictions = np.full((len(ids), 6), np.nan, dtype=np.float32)
    for ep in range(50):
        idx = np.flatnonzero(ids == ep)
        obs = observations(ROOT, table, idx, [ep])
        for i in range(0, len(idx), 8):
            sl = slice(i, i+8)
            batch = {k: v[sl].cuda().float()/255 if v.dtype == torch.uint8 else v[sl] for k,v in obs.items()}
            predictions[idx[sl]] = post(policy.predict_action_chunk(pre(batch))[:, 0]).cpu().numpy()
        del obs
        print(ep, len(idx), flush=True)
    if not np.isfinite(predictions).all():
        raise ValueError("Incomplete or invalid predictions")
    np.savez(CACHE, raw=predictions, ids=ids, frames=table["frame_index"].to_numpy())


if __name__ == "__main__":
    main()
