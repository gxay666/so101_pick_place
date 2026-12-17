"""Compare the two 12,500-step ACT runs in physical units without touching hardware."""
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from so101_act_replay import OUTPUTS, RELATIVE_RUN, RUN, VAL, evaluate
from so101_calibrated_range import AXES


def comparable_config(run: Path) -> dict:
    """Only run names, dataset paths and the action representation may differ."""
    path = run / "checkpoints/012500/pretrained_model/train_config.json"
    cfg = json.loads(path.read_text())
    policy = cfg["policy"]
    relative = policy.pop("use_relative_actions", False)
    names = policy.pop("action_feature_names", None)
    excluded = policy.pop("relative_exclude_joints", None)
    if relative != (run == RELATIVE_RUN) or policy["chunk_size"] != 100:
        raise ValueError(f"Wrong policy in {path}")
    if relative and (names != [f"{key}.pos" for key in AXES] or excluded != ["gripper"]):
        raise ValueError(f"Wrong relative action mask in {path}")
    ds = cfg["dataset"]
    if ds["episodes"] != sorted(range(50), key=lambda i: i in VAL) or ds["eval_split"] != 0.2:
        raise ValueError(f"Wrong split in {path}")
    for key in ("root", "repo_id"):
        ds.pop(key)
    for key in ("job_name", "output_dir"):
        cfg.pop(key)
    return cfg


def arm(values: list[float]) -> float:
    return float(np.mean(values[:5]))


def recorded_starts() -> list[dict]:
    """Keep all 50 measured starts and targets so outliers can be reviewed without changing the split."""
    table = pq.read_table(OUTPUTS / "so101/pick_place_50_act/data", filters=[("frame_index", "=", 0)])
    starts = table.sort_by("episode_index").select(["episode_index", "observation.state", "action"])
    if starts["episode_index"].to_pylist() != list(range(50)):
        raise ValueError("Expected one initial observation per episode")
    return [
        dict(episode=row["episode_index"], validation=row["episode_index"] in VAL,
             measured=row["observation.state"], target=row["action"])
        for row in starts.to_pylist()
    ]


def summary(r: dict) -> dict:
    first = r["first_frames"]
    every = r["modes"]["1"]
    return {
        "start_arm_violations": first["predicted"]["any_joint"],
        "start_shoulder_violations": first["predicted"]["per_axis"]["shoulder_lift"],
        "start_elbow_violations": first["predicted"]["per_axis"]["elbow_flex"],
        "start_shoulder_mae_deg": first["mae"][1],
        "start_shoulder_delta_deg": first["predicted_minus_measured"][1],
        "first_second_arm_violations": r["first_second"]["predicted"]["any_joint"],
        "step1_arm_mae_deg": every["raw"]["arm_mae_deg"],
        "step1_gripper_mae": every["raw"]["grip_mae"],
        "step1_arm_violations": every["outside_calibration"]["any_joint"],
        "step1_gripper_violations": every["raw"]["grip_outside"],
        "step1_any_violations": every["outside_calibration"]["any_channel"],
        "worst_step_deg": every["raw"]["worst_step_deg"],
        "step1_stopped_episodes": len(every["stopped"]),
        "chunk_arm_mae_deg": arm(r["chunk"]["mae"]),
        "chunk_gripper_mae": r["chunk"]["mae"][5],
        "queue100_arm_mae_deg": r["modes"]["100"]["raw"]["arm_mae_deg"],
    }


def main() -> None:
    if comparable_config(RUN) != comparable_config(RELATIVE_RUN):
        raise ValueError("Training configurations do not match")
    baseline, relative = evaluate(RUN), evaluate(RELATIVE_RUN)
    if baseline["frames"] != 3081 or baseline["chunk"]["targets"] != 258600:
        raise ValueError("Unexpected number of validation frames or valid targets")
    episodes = {
        str(ep): [arm(r["episode_first_mae"][str(ep)]) for r in (baseline, relative)]
        for ep in VAL
    }
    results = {"absolute": summary(baseline), "relative": summary(relative)}
    print(f"{'metric':<32} {'absolute':>10} {'relative':>10}")
    for key, value in results["absolute"].items():
        print(f"{key:<32} {value:10.3f} {results['relative'][key]:10.3f}")
    wins = sum(after < before for before, after in episodes.values())
    print(f"Lower step-1 arm MAE in {wins}/{len(VAL)} episodes")
    report = dict(summary=results, axes=AXES, recorded_starts=recorded_starts(),
                  step1_arm_mae_by_episode_deg=episodes, relative_wins=wins,
                  absolute=baseline, relative=relative)
    for name, data in (("comparison_012500", report), ("replay_012500", relative)):
        path = RELATIVE_RUN / f"{name}.json"
        path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
        print(path)


if __name__ == "__main__":
    main()
