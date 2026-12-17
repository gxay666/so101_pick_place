"""Offline validation for intervention-recording sessions (no hardware access)."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from so101_calibrated_range import AXES, calibrated_range, load_calibration, margins


def load_jsonl(path):
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no} 不是有效 JSON: {exc}") from exc
    return rows


def check_video(path, timestamps_path, expect_shape=(480, 640, 3)):
    errors, warnings = [], []
    if not path.is_file():
        return dict(errors=[f"缺少视频 {path}"], warnings=[], frames=None, shape=None)
    if not timestamps_path.is_file():
        return dict(errors=[f"缺少视频时间戳 {timestamps_path}"], warnings=[], frames=None, shape=None)
    stamps = np.asarray(json.loads(timestamps_path.read_text()), dtype=float)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return dict(errors=[f"无法打开视频 {path}"], warnings=[], frames=None, shape=None)
    frames = 0
    shape = None
    while True:
        if not cap.grab():
            break
        if frames == 0:
            ok2, img = cap.retrieve()
            if ok2:
                shape = tuple(img.shape)
        frames += 1
    cap.release()
    if frames == 0:
        errors.append("视频无有效帧")
    if shape is not None and (shape[0] != expect_shape[0] or shape[1] != expect_shape[1]):
        errors.append(f"视频分辨率异常：{shape}")
    if len(stamps) != frames:
        errors.append(f"视频帧数 {frames} 与时间戳数 {len(stamps)} 不一致")
    if len(stamps) > 1:
        diffs = np.diff(stamps)
        if (diffs <= 0).any():
            errors.append("视频时间戳非单调递增")
        if diffs.max() > 0.20:
            warnings.append(f"视频最大帧间隔 {diffs.max()*1000:.0f} ms")
    return dict(
        errors=errors, warnings=warnings, frames=frames, shape=shape,
        first_t=float(stamps[0]) if len(stamps) else None,
        last_t=float(stamps[-1]) if len(stamps) else None,
        max_gap_ms=float(np.diff(stamps).max() * 1000) if len(stamps) > 1 else None,
    )


def check_episode(dataset_dir, meta_path, bounds):
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    episode_id = int(meta.get("episode_id", meta_path.stem.split("_")[-1]))
    errors, warnings = [], []
    raw_path = Path(meta.get("raw_log", dataset_dir / "raw" / f"episode_{episode_id:04d}.jsonl"))
    if not raw_path.is_file():
        return {
            "episode_id": episode_id, "ok": False,
            "errors": [f"缺少 raw 日志：{raw_path}"], "warnings": [],
        }
    rows = load_jsonl(raw_path)
    if not rows:
        return {"episode_id": episode_id, "ok": False, "errors": ["raw 日志为空"], "warnings": []}

    for key in ("seconds", "state", "target", "leader_raw", "mode", "intervention"):
        missing = [i for i, row in enumerate(rows) if key not in row]
        if missing:
            errors.append(f"{len(missing)} 帧缺少 {key}，首帧 {missing[0]}")
    if errors:
        return {"episode_id": episode_id, "ok": False, "errors": errors, "warnings": warnings}

    times = np.asarray([row["seconds"] for row in rows], dtype=float)
    state = np.asarray([row["state"] for row in rows], dtype=float)
    target = np.asarray([row["target"] for row in rows], dtype=float)
    leader = np.asarray(
        [row["leader_raw"] if row["leader_raw"] is not None else [np.nan] * 6 for row in rows],
        dtype=float,
    )
    modes = [row["mode"] for row in rows]
    flags = [bool(row["intervention"]) for row in rows]
    if not np.isfinite(times).all() or (np.diff(times) <= 0).any():
        errors.append("控制循环时间戳非严格递增")
    if state.shape != (len(rows), 6) or target.shape != (len(rows), 6):
        errors.append("state/target 维度不是 N×6")
    elif not (np.isfinite(state).all() and np.isfinite(target).all()):
        errors.append("state/target 存在无效值")
    else:
        if (margins(state, bounds) < -1e-3).any():
            bad = AXES[int(np.where(margins(state, bounds) < -1e-3)[1][0])]
            errors.append(f"实测状态超出校准范围（{bad}）")
        if (margins(target, bounds) < -1e-3).any():
            bad = AXES[int(np.where(margins(target, bounds) < -1e-3)[1][0])]
            errors.append(f"目标超出校准范围（{bad}）")
    leader_missing = int((~np.isfinite(leader)).any(axis=1).sum())
    if leader_missing:
        warnings.append(f"{leader_missing}/{len(rows)} 帧缺少有效主臂位置")
    if any(m not in ("policy", "takeover") for m in modes):
        errors.append("mode 存在非 policy/takeover 值")
    if flags != [m == "takeover" for m in modes]:
        errors.append("intervention 标记与 mode 不一致")
    policy_idx = [i for i, m in enumerate(modes) if m == "policy"]
    takeover_idx = [i for i, m in enumerate(modes) if m == "takeover"]
    if not policy_idx:
        errors.append("没有策略运行段")
    if policy_idx and takeover_idx and max(policy_idx) > min(takeover_idx):
        errors.append("接管开始后又出现 policy 帧")
    if takeover_idx:
        takeover_start = float(times[takeover_idx[0]])
        intervention_start = meta.get("takeover_start_s")
        if intervention_start is None:
            errors.append("meta 缺少 takeover_start_s")
        elif abs(takeover_start - float(intervention_start)) > 0.25:
            warnings.append("meta takeover_start_s 与日志首接管帧时间差 >0.25s")
        if float(times[takeover_idx[0]]) < 0.8:
            warnings.append(f"接管前策略段仅 {times[takeover_idx[0]]:.2f}s，偏短")
        if flags and not any(flags):
            errors.append("无 intervention 帧")
    else:
        warnings.append("本条没有人工接管")
    policy_rows = [rows[i] for i in policy_idx]
    if policy_rows:
        missing_raw = sum(1 for row in policy_rows if row.get("policy_raw") is None)
        missing_tgt = sum(1 for row in policy_rows if row.get("policy_target") is None)
        if missing_raw or missing_tgt:
            errors.append(f"policy 帧缺少 policy_raw({missing_raw}) 或 policy_target({missing_tgt})")
        if not meta.get("write_attempted"):
            warnings.append("meta.write_attempted 为 false")

    dts = np.diff(times)
    summary = {
        "episode_id": episode_id,
        "samples": len(rows),
        "duration_s": round(float(times[-1] - times[0]), 3),
        "mean_hz": round(float(1.0 / np.median(dts)), 2) if len(dts) else None,
        "max_dt_ms": round(float(dts.max() * 1000), 1) if len(dts) else None,
        "policy_samples": len(policy_idx),
        "takeover_samples": len(takeover_idx),
        "pre_takeover_s": round(float(times[takeover_idx[0]]), 3) if takeover_idx else None,
        "reason": meta.get("reason"),
        "status": meta.get("status"),
        "ended_reason": meta.get("ended_reason"),
        "outcome": meta.get("outcome"),
        "valid_positive_candidate": meta.get("valid_positive_candidate"),
        "max_target_state_gap": (
            np.round(np.abs(target - state).max(axis=0), 2).tolist()
            if state.shape == target.shape else None
        ),
        "leader_missing_frames": leader_missing,
    }

    videos = {}
    for cam in ("top", "wrist"):
        path = dataset_dir / "videos" / f"episode_{episode_id:04d}_{cam}.mp4"
        stamps_path = dataset_dir / "videos" / f"episode_{episode_id:04d}_{cam}_timestamps.json"
        v = check_video(path, stamps_path)
        videos[cam] = v
        errors.extend(f"{cam}: {msg}" for msg in v["errors"])
        warnings.extend(f"{cam}: {msg}" for msg in v["warnings"])
    if all(videos[c].get("last_t") is not None for c in ("top", "wrist")):
        end_s = float(times[-1] - times[0])
        for cam in ("top", "wrist"):
            if videos[cam]["last_t"] < end_s - 0.5:
                warnings.append(
                    f"{cam}: 视频最后时间 {videos[cam]['last_t']:.2f}s 早于日志结束 {end_s:.2f}s"
                )
            if videos[cam].get("first_t") is not None and videos[cam]["first_t"] > 0.5:
                warnings.append(f"{cam}: 视频首帧晚于开始 {videos[cam]['first_t']:.2f}s")
    return {
        "episode_id": episode_id,
        "ok": not errors,
        "errors": errors,
        "warnings": warnings,
        "summary": summary,
        "videos": {k: {kk: vv for kk, vv in v.items() if kk not in ("errors", "warnings")} for k, v in videos.items()},
    }


def validate_directory(dataset_dir):
    dataset_dir = Path(dataset_dir).resolve()
    bounds = calibrated_range(load_calibration())
    meta_paths = sorted((dataset_dir / "meta").glob("episode_*.json"))
    episodes = [check_episode(dataset_dir, path, bounds) for path in meta_paths]
    report = {
        "dataset_dir": str(dataset_dir),
        "episodes": episodes,
        "total": len(episodes),
        "passed": sum(1 for e in episodes if e["ok"]),
        "failed": sum(1 for e in episodes if not e["ok"]),
        "valid_positive_candidates": sum(
            1 for e in episodes if (e.get("summary") or {}).get("valid_positive_candidate")
        ),
    }
    out = dataset_dir / "meta" / "validation_report.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(f"数据集：{dataset_dir}")
    print(f"共 {report['total']} 条，结构/数值通过 {report['passed']}，失败 {report['failed']}，"
          f"正向候选 {report['valid_positive_candidates']}")
    for ep in episodes:
        s = ep.get("summary", {})
        state = "OK" if ep["ok"] else "FAIL"
        print(
            f"  ep{ep['episode_id']:04d} [{state}] samples={s.get('samples')} "
            f"{s.get('duration_s')}s {s.get('mean_hz')}Hz pre_takeover={s.get('pre_takeover_s')}s "
            f"modes={s.get('policy_samples')}/{s.get('takeover_samples')} "
            f"valid={s.get('valid_positive_candidate')}"
        )
        for msg in ep["errors"]:
            print("    ERROR:", msg)
        for msg in ep["warnings"]:
            print("    WARN:", msg)
    print(f"报告：{out}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_dir", type=Path)
    args = parser.parse_args()
    report = validate_directory(args.dataset_dir)
    raise SystemExit(1 if report["failed"] else 0)


if __name__ == "__main__":
    main()
