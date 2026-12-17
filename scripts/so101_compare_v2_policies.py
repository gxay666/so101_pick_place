"""Compare V2 policy checkpoints on the four recorded holdout episodes."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from lerobot.configs import PreTrainedConfig
from lerobot.policies.factory import get_policy_class, make_pre_post_processors

from so101_act_replay import metrics, replay
from so101_calibrated_range import calibrated_range, load_calibration, range_report
from so101_check_act import OUTPUTS, observations

HOLDOUT = [4, 9, 14, 19]
ROOT = OUTPUTS / "so101/pick_place_v2"
SEED = 1000


def predict(checkpoint, recorded, tasks, batch_size):
    config = PreTrainedConfig.from_pretrained(checkpoint, local_files_only=True)
    policy = get_policy_class(config.type).from_pretrained(
        checkpoint, config=config, local_files_only=True, strict=True
    ).eval()
    pre, post = make_pre_post_processors(config, pretrained_path=checkpoint)
    frame_count = len(tasks)
    kwargs = {}
    if config.type == "smolvla":
        generator = torch.Generator().manual_seed(SEED)
        kwargs["noise"] = torch.randn(
            frame_count, config.chunk_size, config.max_action_dim, generator=generator
        )
    def infer(section):
        batch = {
            key: value[section].to(config.device).float() / 255 if value.dtype == torch.uint8 else value[section]
            for key, value in recorded.items()
        }
        batch["task"] = tasks[section]
        chunk = policy.predict_action_chunk(
            pre(batch), **{key: value[section] for key, value in kwargs.items()}
        )
        return post(chunk).cpu().numpy()

    for _ in range(3):
        infer(slice(0, 1))
    times_ms = []
    for index in np.linspace(0, frame_count - 1, 20, dtype=int):
        start_time = time.perf_counter()
        infer(slice(index, index + 1))
        times_ms.append((time.perf_counter() - start_time) * 1000)
    result = np.concatenate([
        infer(slice(start, start + batch_size)) for start in range(0, frame_count, batch_size)
    ])
    if result.shape != (frame_count, config.chunk_size, 6) or not np.isfinite(result).all():
        raise ValueError(f"Invalid predictions from {checkpoint}")
    return config, result, np.percentile(times_ms, [50, 95]).tolist()


def summarize(chunks, episode_ids, actions, early, bounds, intervals):
    report = {}
    for interval in intervals:
        rows = []
        for episode in HOLDOUT:
            mask = episode_ids == episode
            rows.append((replay(chunks[mask], interval), actions[mask]))
        predictions = np.concatenate([predicted for predicted, _ in rows])
        report[str(interval)] = {
            **metrics(rows),
            "first_second_arm_mae_deg": float(np.abs(predictions[early, :5] - actions[early, :5]).mean()),
            "outside_calibration": range_report(predictions, bounds),
            "episode_arm_mae_deg": {
                str(episode): float(np.abs(predicted[:, :5] - target[:, :5]).mean())
                for episode, (predicted, target) in zip(HOLDOUT, rows, strict=True)
            },
        }
    return report


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True

    table = pq.read_table(ROOT / "data").sort_by("index")
    episode_ids = table["episode_index"].to_numpy()
    idx = np.flatnonzero(np.isin(episode_ids, HOLDOUT))
    selected = table.take(idx)
    task_names = pq.read_table(ROOT / "meta/tasks.parquet").to_pandas().reset_index().set_index("task_index")["task"]
    tasks = task_names.loc[selected["task_index"].to_numpy()].tolist()
    recorded = observations(ROOT, table, idx, HOLDOUT)
    actions = np.asarray(selected["action"].to_pylist())
    early = selected["frame_index"].to_numpy() < 30
    episode_ids = episode_ids[idx]
    bounds = calibrated_range(load_calibration())

    result = {
        "dataset": str(ROOT),
        "episodes": HOLDOUT,
        "frames": len(idx),
        "smolvla_noise_seed": SEED,
        "recorded_targets_outside_calibration": range_report(actions, bounds),
        "checkpoints": {},
        "latency_ms_p50_p95": {},
    }
    for checkpoint in args.checkpoint:
        config, chunks, latency = predict(checkpoint, recorded, tasks, args.batch_size)
        intervals = [steps for steps in sorted({1, 5, 10, 50, config.n_action_steps}) if steps <= config.chunk_size]
        result["checkpoints"][str(checkpoint)] = summarize(
            chunks, episode_ids, actions, early, bounds, intervals
        )
        result["latency_ms_p50_p95"][str(checkpoint)] = latency
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print(f"Finished {checkpoint}", flush=True)


if __name__ == "__main__":
    main()
