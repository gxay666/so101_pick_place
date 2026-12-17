"""Record SmolVLA rollouts with optional leader-arm manual takeover (intervention data).

Nothing is written unless --execute is given. During an episode:
  t / Enter  switch from policy to manual leader control (relative to takeover pose)
  f          finish and save this episode
  x / Ctrl+C abort and disarm
Raw JSONL logs and lossless-timestamp videos are written under the chosen dataset directory.
"""

import argparse
import json
import os
import select
import signal
import subprocess
import sys
import termios
import threading
import time
import tty
from contextlib import ExitStack, contextmanager
from datetime import datetime
from pathlib import Path

# SmolVLA loads the local SmolVLM2 cache; without offline flags transformers may hang
# trying to resolve the base model revision over the network.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import cv2
import numpy as np
import torch

from lerobot.motors import Motor, MotorCalibration, MotorNormMode, SerialMotorsBus
from lerobot.utils.constants import HF_LEROBOT_CALIBRATION

from so101_act_preview import (
    OpenCVCamera, OpenCVCameraConfig, ROOT, WRIST, ZMQCamera, ZMQCameraConfig,
    bridge, check_devices, check_passive, make_bus, positions, prepare,
)
from so101_calibrated_range import AXES, calibrated_range, margins
from so101_check_bc import limits
from so101_deploy import STOP, guard, scene_difference, shutdown
from so101_elbow_probe import read_raw
from so101_short_loop import fresh_pair
from so101_v2 import DATA as V2_DATA, FOLLOWER, LEADER, TASK, check as check_v2
import so101_smolvla_control as smol
from so101_v2_rollout import (
    TOP_ALIGN, align_top, checked_target, retry_start,
    scene_references, select_reference,
)

DEFAULT_DATASET = ROOT / "outputs/so101/pick_place_v2_intervention_20261215"
LEADER_CAL = HF_LEROBOT_CALIBRATION / "teleoperators/so_leader/so101_leader.json"
REASONS = ("shallow_descent", "early_close_offset", "knock_over", "hover_no_transport", "safety", "other")
# Present_Current raw units (STS3215 ~6.5 mA/LSB). Gripper legitimately draws more when holding.
CURRENT_LIMITS = np.array([250.0, 250.0, 250.0, 250.0, 250.0, 500.0])


def make_leader_bus():
    if not LEADER_CAL.is_file():
        raise RuntimeError(f"主臂校准文件不存在：{LEADER_CAL}")
    config = json.loads(LEADER_CAL.read_text())
    cal = {name: MotorCalibration(**values) for name, values in config.items()}
    if set(cal) != set(AXES):
        raise RuntimeError("主臂校准关节名不匹配")
    motors = {
        name: Motor(
            cal[name].id,
            "sts3215",
            MotorNormMode.RANGE_0_100 if name == "gripper" else MotorNormMode.DEGREES,
        )
        for name in AXES
    }
    bus = SerialMotorsBus(port=LEADER, motors=motors, calibration=cal)
    bus.default_timeout = 150
    return bus


def relative_desired(anchor_state, leader_anchor, leader_now):
    """Map leader motion since takeover onto the follower pose at takeover."""
    anchor = np.asarray(anchor_state, dtype=float)
    l0 = np.asarray(leader_anchor, dtype=float)
    now = np.asarray(leader_now, dtype=float)
    if anchor.shape != (6,) or l0.shape != (6,) or now.shape != (6,):
        raise ValueError("需要六维主从关节向量")
    if not (np.isfinite(anchor).all() and np.isfinite(l0).all() and np.isfinite(now).all()):
        raise ValueError("主从关节向量包含无效值")
    return anchor + (now - l0)


def clip_manual_target(desired, measured, previous, dt, bounds):
    """Calibration + demo-derived offset/step clipping without rejecting human input."""
    desired, measured, previous = map(lambda x: np.asarray(x, dtype=float), (desired, measured, previous))
    if desired.shape != (6,) or measured.shape != (6,) or previous.shape != (6,):
        raise ValueError("需要六维目标/实测向量")
    if not (np.isfinite(desired).all() and np.isfinite(measured).all() and np.isfinite(previous).all()):
        raise ValueError("目标或实测包含无效值")
    low, high, offset, step = [np.asarray(x, dtype=float) for x in bounds]
    scale = min(1.0, max(0.0, float(dt)) * 30.0)
    allowed = step * scale
    target = np.clip(desired, low, high)
    target = np.clip(target, measured - offset, measured + offset)
    target = np.clip(target, previous - allowed, previous + allowed)
    clipped = np.abs(target - desired) > 1e-6
    return target, clipped


def read_prompt_line(prompt=""):
    """Read one terminal line directly from the fd (avoids input() read-ahead buffering)."""
    print(prompt, end="", flush=True)
    fd = sys.stdin.fileno()
    data = bytearray()
    while True:
        chunk = os.read(fd, 1)
        if not chunk or chunk in (b"\r", b"\n"):
            break
        data.extend(chunk)
    return data.decode(errors="ignore").strip()


class KeyReader:
    """Non-blocking single-key reader for an interactive terminal."""

    def __init__(self):
        if not sys.stdin.isatty():
            raise RuntimeError("录制需要交互终端（stdin 不是 TTY）")
        self.fd = sys.stdin.fileno()
        self.old = None

    def __enter__(self):
        self.old = termios.tcgetattr(self.fd)
        tty.setcbreak(self.fd)
        return self

    def __exit__(self, *_):
        if self.old is not None:
            termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old)
            self.old = None

    def read_keys(self):
        keys = []
        while select.select([self.fd], [], [], 0)[0]:
            try:
                data = os.read(self.fd, 1)
            except OSError:
                break
            if not data:
                break
            keys.append(data.decode(errors="ignore"))
        return keys


class VideoRecorder:
    """Write every new camera frame at its real timestamp; 30 FPS is only the container rate."""

    def __init__(self, camera, path, transform=None):
        self.camera = camera
        self.path = Path(path)
        self.transform = transform
        self.stop_event = threading.Event()
        self.thread = None
        self.writer = None
        self.timestamps = []
        self.error = None

    def start(self, epoch):
        self.writer = cv2.VideoWriter(
            str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (640, 480)
        )
        if not self.writer.isOpened():
            raise RuntimeError(f"无法打开视频写入器：{self.path}")
        self.thread = threading.Thread(target=self._run, args=(epoch,), daemon=True)
        self.thread.start()

    def _run(self, epoch):
        last = None
        try:
            while not self.stop_event.is_set():
                with self.camera.frame_lock:
                    stamp = getattr(self.camera, "latest_timestamp", None)
                    fresh = (
                        stamp is not None and stamp >= epoch
                        and (last is None or stamp > last)
                    )
                    frame = (
                        self.camera.latest_frame.copy()
                        if fresh and getattr(self.camera, "latest_frame", None) is not None
                        else None
                    )
                if fresh:
                    last = stamp
                    if frame is None or frame.shape != (480, 640, 3):
                        raise RuntimeError("相机帧尺寸或格式异常")
                    if self.transform is not None:
                        frame = self.transform(frame)
                    if frame.shape != (480, 640, 3):
                        raise RuntimeError("对齐后相机帧尺寸异常")
                    self.writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
                    self.timestamps.append(float(stamp - epoch))
                time.sleep(0.003)
        except BaseException as exc:  # pragma: no cover - hardware/thread path
            self.error = repr(exc)
        finally:
            if self.writer is not None:
                self.writer.release()

    def stop(self):
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=3.0)
            if self.thread.is_alive():
                raise TimeoutError(f"视频线程未退出：{self.path}")
        if self.error is not None:
            raise RuntimeError(f"视频录制失败：{self.error}")
        times = np.asarray(self.timestamps, dtype=float)
        gaps = np.diff(times) if len(times) > 1 else np.empty(0)
        return {
            "path": str(self.path),
            "frames": int(len(times)),
            "first_t": float(times[0]) if len(times) else None,
            "last_t": float(times[-1]) if len(times) else None,
            "max_gap_ms": float(gaps.max() * 1000) if len(gaps) else None,
            "timestamps": self.timestamps,
        }


def next_episode_index(dataset_dir):
    existing = sorted((dataset_dir / "meta").glob("episode_*.json"))
    return len(existing)


def _write_json(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


@torch.inference_mode()
def record_episode(
    dataset_dir, episode_id, reason, record, *, bus, read_follower, read_leader,
    top, wrist, predictor, bounds, offset, step, policy_seconds, max_total_seconds,
    keys,
):
    raw_path = dataset_dir / "raw" / f"episode_{episode_id:04d}.jsonl"
    top_path = dataset_dir / "videos" / f"episode_{episode_id:04d}_top.mp4"
    wrist_path = dataset_dir / "videos" / f"episode_{episode_id:04d}_wrist.mp4"
    meta_path = dataset_dir / "meta" / f"episode_{episode_id:04d}.json"

    record.update({
        "episode_id": episode_id,
        "reason": reason,
        "status": "recording",
        "started_at": datetime.now().isoformat(),
        "dataset_dir": str(dataset_dir),
        "model": str(smol.MODEL),
        "task": TASK,
        "top_align": TOP_ALIGN.tolist(),
        "video_top": str(top_path),
        "video_wrist": str(wrist_path),
        "raw_log": str(raw_path),
        "takeover_start_s": None,
        "ended_at": None,
        "ended_reason": None,
        "outcome": {},
        "events": [],
        "write_attempted": False,
    })
    _write_json(meta_path, record)

    first_target = True
    queue = smol.Queue()
    last_frames = [0.0, 0.0]
    start = None
    last_write = None
    sample_count = 0
    top_rec = VideoRecorder(top, top_path, transform=align_top)
    wrist_rec = VideoRecorder(wrist, wrist_path)
    raw_log = None
    mode = "policy"
    anchor_state = None
    leader_anchor = None
    takeover_requested = False
    leader_start = None
    ended_reason = None

    def append_sample(sample):
        nonlocal sample_count
        raw_log.write(json.dumps(sample, ensure_ascii=False, allow_nan=False) + "\n")
        raw_log.flush()
        sample_count += 1
        record["samples"] = sample_count

    try:
        # Reset retained servo targets after confirming passive start.
        check_passive(bus)
        origin = read_raw(bus, "Present_Position")
        previous = read_follower()
        start = time.perf_counter()
        epoch = start
        last_write = start
        top_rec.start(epoch)
        wrist_rec.start(epoch)
        raw_log = raw_path.open("x", encoding="utf-8")
        while True:
            guard()
            now = time.perf_counter()
            elapsed = now - start
            if elapsed >= max_total_seconds:
                ended_reason = "max_total_seconds"
                break
            if mode == "policy" and elapsed >= policy_seconds and not first_target:
                ended_reason = "policy_timeout_no_takeover"
                break

            for key in keys.read_keys():
                record["events"].append({
                    "type": "key",
                    "key": repr(key),
                    "seconds": round(time.perf_counter() - start, 3),
                    "mode": mode,
                })
                print(f"收到按键 {key!r}（当前模式 {mode}）", flush=True)
                if mode == "policy":
                    if key in ("f", "F", "q", "Q"):
                        ended_reason = "user_finish_before_takeover"
                    elif key in ("x", "X", "\x03", "\x1b"):
                        ended_reason = "user_abort"
                    elif not first_target:
                        takeover_requested = True
                        print("已收到接管键，将在下一次循环切入人工控制。", flush=True)
                else:
                    if key in ("f", "F", "q", "Q"):
                        ended_reason = "manual_finish"
                    elif key in ("x", "X", "\x03", "\x1b"):
                        ended_reason = "user_abort"
            if ended_reason is not None:
                break

            # Follow the same safety checks as so101_v2_rollout.py.
            measured = read_follower()
            measured_margin = margins(measured, bounds)
            if (measured_margin < -2.0).any():
                raise RuntimeError(f"实测关节位置明显超出校准范围：{np.round(measured_margin, 2).tolist()}")
            status = read_raw(bus, "Status")
            current = read_raw(bus, "Present_Current")
            torque = read_raw(bus, "Torque_Enable")
            expected_torque = [0 if first_target else 1] * len(AXES)
            if torque != expected_torque:
                raise RuntimeError(f"电机扭矩状态异常：{torque}")
            if any(status):
                raise RuntimeError(f"电机故障状态：{status}")
            over_current = np.abs(np.asarray(current, dtype=float)) > CURRENT_LIMITS
            if over_current.any():
                bad_axes = [AXES[i] for i in np.where(over_current)[0]]
                raise RuntimeError(f"电流超过采集限制 {bad_axes}：{current}，limits={CURRENT_LIMITS.tolist()}")

            # Leader telemetry is logged for every tick, even while policy owns the follower.
            leader_now = read_leader()
            if leader_start is None:
                leader_start = leader_now.copy()
            elif mode == "policy" and not first_target and not takeover_requested:
                leader_delta = np.abs(leader_now - leader_start)
                if leader_delta[:5].max() > 18.0 or (
                    (leader_delta[:5] > 8.0).sum() >= 2
                ) or leader_delta[5] > 25.0:
                    takeover_requested = True
                    record["events"].append({
                        "type": "leader_motion_takeover",
                        "seconds": round(time.perf_counter() - start, 3),
                        "leader_delta": np.round(leader_now - leader_start, 2).tolist(),
                    })
                    print("检测到主臂移动，自动切入人工接管。", flush=True)

            if mode == "policy":
                frames, stamps = fresh_pair_collect(
                    top, wrist, last_frames, timeout=5.0 if first_target else 1.0
                )
                frames["top"] = align_top(frames["top"])
                received = time.perf_counter()
                before_predict = received
                try:
                    raw = queue.next(
                        measured,
                        lambda: predictor(prepare(frames, measured)),
                        observation_time=min(stamps),
                        raw_limit=None,
                    )
                    target = smol.constrain(raw, measured, previous, bounds, offset, step)
                finally:
                    decision = dict(
                        queue.info, state=measured.tolist(),
                        camera_age_ms=[1000 * (received - t) for t in stamps],
                        motor_reads_ms=1000 * (before_predict - received),
                        frame_age_ms=1000 * (time.perf_counter() - min(stamps)),
                    )
                    record["last_decision"] = decision
                try:
                    goal = checked_target(target, measured, previous, bounds, offset,
                                          offset if first_target else step)
                except (RuntimeError, ValueError):
                    record["rejected_target"] = {
                        "seconds": elapsed,
                        "measured": measured.tolist(),
                        "predicted": np.where(np.isfinite(target), target, None).tolist(),
                        "last_target": previous.tolist(),
                    }
                    raise
                if retry_start(record, time.perf_counter() - min(stamps), first_target):
                    queue = smol.Queue()
                    last_frames[:] = [time.perf_counter()] * 2
                    continue
                if time.perf_counter() - min(stamps) > 0.20:
                    raise TimeoutError(
                        f"相机帧过旧，帧龄 {1000*(time.perf_counter()-min(stamps)):.1f} ms，"
                        f"已发送 {sample_count} 步"
                    )
                if first_target:
                    if read_raw(bus, "Present_Position") != origin:
                        raise RuntimeError("起点姿态发生变化")
                    if retry_start(record, time.perf_counter() - min(stamps), first_target):
                        queue = smol.Queue()
                        last_frames[:] = [time.perf_counter()] * 2
                        continue
                    guard()
                    bus.sync_write("Goal_Position", dict(zip(AXES, origin, strict=True)), normalize=False)
                    if read_raw(bus, "Goal_Position") != origin:
                        raise RuntimeError("初始目标回读不一致")
                    guard()
                    bus.enable_torque(num_retry=2)
                    record["write_attempted"] = True
                    previous = measured.copy()
                    first_target = False
                    torque = [1] * len(AXES)
                    if time.perf_counter() - min(stamps) > 0.20:
                        raise TimeoutError("写入前相机帧过旧")
                guard()
                bus.sync_write("Goal_Position", goal, num_retry=2)
                sample = {
                    "seconds": time.perf_counter() - start,
                    "wall_time": time.time(),
                    "state": measured.tolist(),
                    "target": target.tolist(),
                    "policy_raw": raw.tolist(),
                    "policy_target": target.tolist(),
                    "leader_raw": leader_now.tolist(),
                    "mode": "policy",
                    "intervention": False,
                    "torque_enable": torque,
                    "status": status,
                    "current": current,
                }
                sample.update(decision)
                sample["gpu_warmup"] = predictor.warm_if_idle(queue.info["index"])
                append_sample(sample)
                previous = target
                last_write = time.perf_counter()

                if takeover_requested:
                    # Switch cleanly at the next control tick using current measured pose as anchor.
                    fresh_leader = read_leader()
                    measured = read_follower()
                    anchor_state = measured.copy()
                    leader_anchor = fresh_leader.copy()
                    mode = "takeover"
                    record["takeover_start_s"] = time.perf_counter() - start
                    record["events"].append({
                        "type": "takeover_start",
                        "seconds": record["takeover_start_s"],
                        "state": measured.tolist(),
                        "leader_raw": fresh_leader.tolist(),
                    })
                    print(
                        f"已接管：t={record['takeover_start_s']:.2f}s。策略已停止；从臂从现在起跟随主臂的绝对关节位置"
                        "（与遥操作一致，带限速防跳变）。请把主臂摆到目标姿态，完成后按 f 结束保存。",
                        flush=True,
                    )
                    # Hold current pose on the first manual write.
                    manual_desired, clipped = clip_manual_target(
                        anchor_state, measured, previous, 1 / 30, (bounds[0], bounds[1], offset, step)
                    )
                    guard()
                    bus.sync_write("Goal_Position",
                                   dict(zip(AXES, manual_desired.tolist(), strict=True)), num_retry=2)
                    previous = manual_desired
                    last_write = time.perf_counter()
                    now = time.perf_counter()
                    append_sample({
                        "seconds": now - start,
                        "wall_time": time.time(),
                        "state": measured.tolist(),
                        "target": manual_desired.tolist(),
                        "policy_raw": None,
                        "policy_target": None,
                        "leader_raw": fresh_leader.tolist(),
                        "leader_commanded_target": anchor_state.tolist(),
                        "manual_clipped": clipped.tolist(),
                        "mode": "takeover",
                        "intervention": True,
                        "torque_enable": torque,
                        "status": status,
                        "current": current,
                    })
                continue

            # ---------------- manual takeover mode ----------------
            now = time.perf_counter()
            with top.frame_lock, wrist.frame_lock:
                stamps = (
                    top.latest_timestamp if top.latest_timestamp is not None else now - 1,
                    wrist.latest_timestamp if wrist.latest_timestamp is not None else now - 1,
                )
            # Absolute leader pose = standard teleop mapping. It is slew/offset clipped
            # against the current follower state below, so a distant leader target ramps
            # smoothly instead of jumping.
            desired = np.asarray(leader_now, dtype=float)
            dt = now - last_write
            target, clipped = clip_manual_target(
                desired, measured, previous, dt, (bounds[0], bounds[1], offset, step)
            )
            if not np.isfinite(target).all() or (margins(target, bounds) < 0).any():
                raise RuntimeError("人工目标超出安全范围")
            goal = dict(zip(AXES, target.tolist(), strict=True))
            guard()
            bus.sync_write("Goal_Position", goal, num_retry=2)
            append_sample({
                "seconds": time.perf_counter() - start,
                "wall_time": time.time(),
                "state": measured.tolist(),
                "target": target.tolist(),
                "policy_raw": None,
                "policy_target": None,
                "leader_raw": leader_now.tolist(),
                "leader_commanded_target": desired.tolist(),
                "manual_clipped": clipped.tolist(),
                "camera_age_ms": [1000 * (now - t) for t in stamps],
                "mode": "takeover",
                "intervention": True,
                "torque_enable": torque,
                "status": status,
                "current": current,
            })
            previous = target
            last_write = time.perf_counter()
            time.sleep(max(0.0, now + 1 / 30 - time.perf_counter()))
    except BaseException as exc:
        record["error"] = repr(exc)
        ended_reason = ended_reason or "error"
        raise
    finally:
        if raw_log is not None:
            raw_log.close()
        video_info = {}
        try:
            video_info["top"] = top_rec.stop()
            video_info["wrist"] = wrist_rec.stop()
        except BaseException as exc:
            record["video_error"] = repr(exc)
        for key in ("top", "wrist"):
            info = video_info.get(key, {})
            if "timestamps" in info:
                stamps = info.pop("timestamps")
                stamp_path = dataset_dir / "videos" / f"episode_{episode_id:04d}_{key}_timestamps.json"
                _write_json(stamp_path, stamps)
                info["timestamps_path"] = str(stamp_path)
        record["video"] = video_info
        record["samples"] = sample_count
        record["ended_reason"] = ended_reason or record.get("ended_reason")
        record["ended_at"] = datetime.now().isoformat()
        if start is not None and record.get("takeover_start_s") is not None:
            record["takeover_end_s"] = time.perf_counter() - start
        record["status"] = "complete" if ended_reason in (
            "manual_finish", "policy_timeout_no_takeover", "user_finish_before_takeover", "max_total_seconds"
        ) else "aborted"
        if not first_target:
            try:
                shutdown(bus)
                record["all_off"] = True
            except BaseException as exc:
                record["all_off"] = False
                record["shutdown_error"] = repr(exc)
        if sample_count == 0 and not record.get("write_attempted"):
            # No motion was ever attempted (for example camera-pair timeout at startup):
            # archive the diagnostic meta apart so the next run reuses this episode number.
            failed_dir = dataset_dir / "meta" / "failed_attempts"
            failed_dir.mkdir(parents=True, exist_ok=True)
            failed_meta = failed_dir / datetime.now().strftime(
                f"episode_{episode_id:04d}_%Y%m%d_%H%M%S.json"
            )
            _write_json(failed_meta, record)
            for stale in (
                raw_path, top_path, wrist_path, meta_path,
                dataset_dir / "videos" / f"episode_{episode_id:04d}_top_timestamps.json",
                dataset_dir / "videos" / f"episode_{episode_id:04d}_wrist_timestamps.json",
            ):
                if stale.exists():
                    stale.unlink(missing_ok=True)
            record["failed_attempt_meta"] = str(failed_meta)
        else:
            _write_json(meta_path, record)

    return record, raw_path, meta_path


def check_leader_device():
    leader_path = Path(LEADER)
    if not leader_path.is_char_device():
        raise RuntimeError(
            f"主臂串口不存在：{LEADER}。请确认主臂 USB 串口已按遥操作指令附加到 WSL。"
        )
    if subprocess.run(["fuser", str(leader_path.resolve())], capture_output=True).returncode != 1:
        raise RuntimeError(f"主臂串口被占用：{LEADER}")


def fresh_pair_collect(top, wrist, last, timeout=1.0, max_age=0.08):
    """Like fresh_pair, but tolerates brief camera jitter and reports per-camera ages."""
    until = time.perf_counter() + timeout
    while time.perf_counter() < until:
        with top.frame_lock, wrist.frame_lock:
            stamps = (
                top.latest_timestamp if top.latest_timestamp is not None else None,
                wrist.latest_timestamp if wrist.latest_timestamp is not None else None,
            )
            now = time.perf_counter()
            if (
                all(t is not None and t > prev and 0 <= now - t <= max_age
                    for t, prev in zip(stamps, last, strict=True))
                and top.latest_frame is not None and wrist.latest_frame is not None
            ):
                frames = {"top": top.latest_frame.copy(), "wrist": wrist.latest_frame.copy()}
                last[:] = stamps
                return frames, stamps
        time.sleep(0.0012)
    now = time.perf_counter()
    top_age = None if top.latest_timestamp is None else round((now - top.latest_timestamp) * 1000, 1)
    wrist_age = None if wrist.latest_timestamp is None else round((now - wrist.latest_timestamp) * 1000, 1)
    top_alive = bool(top.thread is not None and top.thread.is_alive())
    wrist_alive = bool(wrist.thread is not None and wrist.thread.is_alive())
    raise TimeoutError(
        f"相机帧超时 {timeout:.1f}s：top_age_ms={top_age} wrist_age_ms={wrist_age} "
        f"top_thread={top_alive} wrist_thread={wrist_alive}"
    )


@contextmanager
def logged_bridge(log_path):
    """Start the Windows top-camera bridge with output captured to a log file."""
    from so101_act_preview import available
    log_path = Path(log_path)
    if available(5555):
        yield {"started": False, "log": None, "proc": None}
        return
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = log_path.open("ab", buffering=0)
    log_file.write(f"\n=== bridge start {datetime.now().isoformat()} ===\n".encode())
    proc = subprocess.Popen(
        [sys.executable, "-u", str(ROOT / "scripts/so101_windows_top_camera.py")],
        stdout=log_file, stderr=subprocess.STDOUT, start_new_session=True,
    )
    state = {"started": True, "log": str(log_path), "proc": proc}
    try:
        yield state
    finally:
        rc = proc.poll()
        if rc is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        log_file.write(
            f"=== bridge stop {datetime.now().isoformat()} pre_stop_rc={rc} final_rc={proc.poll()} ===\n".encode()
        )
        log_file.close()


class CameraSession:
    """Top ZMQ + wrist camera session; can be fully closed and reopened on camera timeout."""

    def __init__(self, dataset_dir):
        self.stack = ExitStack()
        self.log_path = dataset_dir / "meta" / "logs" / (
            "bridge_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".log"
        )
        try:
            self.bridge_state = self.stack.enter_context(logged_bridge(self.log_path))
            print(f"顶视相机桥接日志：{self.log_path}", flush=True)
            self.top = ZMQCamera(ZMQCameraConfig(
                server_address="127.0.0.1", camera_name="top",
                width=640, height=480, fps=30, timeout_ms=1500,
            ))
            self.top.connect(warmup=False)
            self.stack.callback(self.top.disconnect)
            self.top.async_read(timeout_ms=12000)
            self.wrist = OpenCVCamera(OpenCVCameraConfig(
                index_or_path=WRIST, width=640, height=480, fps=30, fourcc="MJPG",
            ))
            self.wrist.connect()
            self.stack.callback(self.wrist.disconnect)
            self.last_frames = [0.0, 0.0]
            fresh, _ = fresh_pair_collect(
                self.top, self.wrist, self.last_frames, timeout=12.0, max_age=0.08
            )
            self.scene = fresh
            self.scene["top"] = align_top(self.scene["top"])
        except BaseException:
            self.stack.close()
            raise

    def close(self):
        try:
            self.stack.close()
        except BaseException as exc:  # pragma: no cover - hardware teardown
            print(f"关闭相机会话时出错：{exc!r}", flush=True)


def open_camera_session(dataset_dir, attempts=2):
    last_error = None
    for attempt in range(1, attempts + 1):
        try:
            return CameraSession(dataset_dir)
        except BaseException as exc:
            last_error = exc
            print(f"打开相机会话失败（第 {attempt}/{attempts} 次）：{exc!r}", flush=True)
            if attempt < attempts:
                time.sleep(3.0)
    raise RuntimeError(f"无法打开双相机：{last_error!r}")


def preflight_readonly(dataset_dir):
    """Read-only hardware/camera check plus model/dataset path checks."""
    if not LEADER_CAL.is_file():
        raise RuntimeError(f"主臂校准文件不存在：{LEADER_CAL}")
    check_leader_device()
    from so101_v2_preflight import check_arm, check_images
    from so101_calibrated_range import CAL_PATH
    path = ROOT / "outputs/preview" / datetime.now().strftime("v2_preflight_%Y%m%d_%H%M%S_%f")
    leader = HF_LEROBOT_CALIBRATION / "teleoperators/so_leader/so101_leader.json"
    report = {}
    for key, func, args in [("leader", check_arm, (LEADER, leader)),
                            ("follower", check_arm, (FOLLOWER, CAL_PATH)),
                            ("images", check_images, (path,))]:
        try:
            report[key] = func(*args)
        except Exception as exc:
            report[key] = dict(error=repr(exc))
        item = report[key]
        if "state" in item:
            print(key, "实测", np.round(item["state"], 2),
                  "距各轴端点余量", np.round(item["margin"], 2), flush=True)
            if min(item["margin"][1:3]) < 3:
                print("起点提示：肩或肘距校准端点不足 3°。", flush=True)
        else:
            print(key, item, flush=True)
    if all("state" in report[k] for k in ("leader", "follower")):
        m, f = report["leader"], report["follower"]
        report["initial_delta"] = np.subtract(m["state"], f["state"]).tolist()
        report["leader_in_follower_range"] = bool(np.all(
            margins(np.array(m["state"]), (np.array(f["low"]), np.array(f["high"]))) >= 0
        ))
        print("初始差值", report["initial_delta"],
              "主臂是否在从臂范围", report["leader_in_follower_range"], flush=True)
    _write_json(path.with_suffix(".json"), report)
    errors = []
    for key in ("leader", "follower", "images"):
        if "error" in report[key]:
            errors.append(f"{key}: {report[key]['error']}")
    for key in ("leader", "follower"):
        item = report.get(key, {})
        if "raw" not in item:
            continue
        raw = item["raw"]
        if any(raw["Status"]):
            errors.append(f"{key}: Status 非零 {raw['Status']}")
        if any(m < -1e-6 for m in item["margin"]):
            errors.append(f"{key}: 实测超出校准范围 margin={np.round(item['margin'], 2).tolist()}")
        calibrated = item.get("calibration", {})
        raw_bad = []
        for axis, pos in zip(AXES, raw["Present_Position"], strict=True):
            cal = calibrated.get(axis, {})
            if cal and not cal["range_min"] <= pos <= cal["range_max"]:
                raw_bad.append((axis, pos, cal["range_min"]))
        if raw_bad:
            # A fully closed gripper can sit a few ticks below its calibrated endpoint
            # while the normalized state stays exactly at 0.0 (margin >= 0).
            tolerated = all(item["margin"][AXES.index(axis)] >= -1e-6 for axis, _, _ in raw_bad)
            if tolerated:
                print(f"{key} 提示：原始刻度略超校准端点但归一化状态仍在边界内 {raw_bad}", flush=True)
            else:
                errors.append(f"{key}: 原始刻度超出校准范围 {raw_bad}")
    if report.get("leader_in_follower_range") is False:
        errors.append("leader_in_follower_range=False")
    if errors:
        print(path.with_suffix(".json"), flush=True)
        raise SystemExit("只读检查发现异常，请先核对报告：" + "；".join(errors))
    if not smol.MODEL.is_dir():
        raise RuntimeError(f"模型目录不存在：{smol.MODEL}")
    if not V2_DATA.is_dir():
        raise RuntimeError(f"V2 数据目录不存在：{V2_DATA}")
    dataset_dir.mkdir(parents=True, exist_ok=True)
    for sub in ("raw", "videos", "meta"):
        (dataset_dir / sub).mkdir(exist_ok=True)
    print(f"只读检查通过；报告：{path.with_suffix('.json')}；数据集目录：{dataset_dir}", flush=True)
    return report

@torch.inference_mode()
def execute_collection(dataset_dir, count, policy_seconds, max_total_seconds, default_reason):
    if STOP.exists():
        raise RuntimeError("检测到 STOP_ACT，未启动。请确认现场安全后由操作者自行移除该锁再运行。")
    print("检查主从串口、腕部相机和主臂校准...", flush=True)
    check_devices()
    check_leader_device()
    if not smol.MODEL.is_dir():
        raise RuntimeError(f"模型目录不存在：{smol.MODEL}")
    for sub in ("raw", "videos", "meta"):
        (dataset_dir / sub).mkdir(parents=True, exist_ok=True)
    print("读取 V2 数据、示范统计和同场景参考...", flush=True)
    episodes, table, _ = check_v2(V2_DATA)
    model_config = json.loads((smol.MODEL / "train_config.json").read_text())["dataset"]
    validation = model_config["episodes"][-4:]
    if len(episodes) != 20 or validation != [4, 9, 14, 19]:
        raise RuntimeError("数据与模型划分不符")
    state, action = [np.asarray(table[k].to_pylist()) for k in ("observation.state", "action")]
    _, _, offset, step = limits(state, action, table["episode_index"].to_numpy(), validation)
    references = scene_references(episodes, model_config["episodes"][:-4])
    torch.set_num_threads(4)
    dummy = np.zeros((480, 640, 3), dtype=np.uint8)
    sample = prepare({"top": dummy, "wrist": dummy}, np.zeros(6, dtype=np.float32))
    print("加载 SmolVLA 模型（本地离线缓存，通常约 10 秒）...", flush=True)
    predictor = smol.Predictor()
    print("捕获推理计算图...", flush=True)
    predictor(sample, verify=True)
    print("已加载 SmolVLA 累计 1500 步模型并完成图捕获。", flush=True)

    with ExitStack() as stack:
        guard()
        print("连接主从臂与双相机...", flush=True)
        bus = make_bus()
        read_follower = stack.enter_context(positions(bus))
        check_passive(bus)
        if any(read_raw(bus, "Status")) or any(read_raw(bus, "Operating_Mode")):
            raise RuntimeError("从臂电机状态或工作模式异常")
        leader_bus = make_leader_bus()
        read_leader = stack.enter_context(positions(leader_bus))
        if any(read_raw(leader_bus, "Status")):
            raise RuntimeError("主臂电机状态异常")
        if any(read_raw(leader_bus, "Torque_Enable")):
            print("主臂扭矩未关，正在关闭以便手持。", flush=True)
            leader_bus.disable_torque()
            if any(read_raw(leader_bus, "Torque_Enable")):
                raise RuntimeError("主臂扭矩无法关闭")
        bounds = calibrated_range(bus.calibration)
        cam = open_camera_session(dataset_dir)
        print("主从臂与双相机已就绪。", flush=True)

        recorded = 0
        errors = []
        camera_restarts = 0
        try:
            while recorded < count:
                episode_id = next_episode_index(dataset_dir)
                reason = default_reason or "unclassified"
                print(
                    "\n准备录制第 "
                    f"{episode_id} 条（{reason}）。请确认：\n"
                    "  1) 玩偶在蓝色底座原位、白盒摆正、机械臂处于休息位；\n"
                    "  2) 主臂可自由活动，手持主臂随时准备接管；\n"
                    "  3) 终端保持焦点；录制中按 t/回车接管，或把主臂移到目标姿态（单轴>18°/两轴>8°）自动接管。\n"
                    "录制中按键：t/回车=人工接管，f=结束并保存，x/Ctrl+C=中止卸力。\n"
                    "看到“已接管”后策略才会停止；接管为绝对位置跟随（与遥操作一致，带限速防跳变）。\n"
                    "按回车开始（输入 r 跳过此条）: ",
                    flush=True,
                )
                line = read_prompt_line().lower()
                if line == "r":
                    continue
                if STOP.exists():
                    raise RuntimeError("检测到 STOP_ACT，停止后续录制")
                top, wrist, last_frames = cam.top, cam.wrist, cam.last_frames
                predictor(sample)  # keep GPU warm before the timed episode
                for attempt in range(3):
                    try:
                        fresh, _ = fresh_pair_collect(top, wrist, last_frames, timeout=3.0)
                        break
                    except TimeoutError as exc:
                        print(f"开始前相机帧未就绪：{exc}", flush=True)
                        if attempt == 2:
                            raise
                        print("自动重启相机桥后重试（未写入动作）。", flush=True)
                        cam.close()
                        time.sleep(3.0)
                        cam = open_camera_session(dataset_dir)
                        top, wrist, last_frames = cam.top, cam.wrist, cam.last_frames
                fresh["top"] = align_top(fresh["top"])
                record = {"bridge_log": str(cam.log_path)}
                select_reference(fresh["top"], references, record)
                record["scene_at_start"] = list(scene_difference(
                    fresh["top"], references[record["scene_reference"]["episode"]]
                ))
                try:
                    with KeyReader() as keys:
                        record, raw_path, meta_path = record_episode(
                            dataset_dir, episode_id, reason, record,
                            bus=bus, read_follower=read_follower, read_leader=read_leader,
                            top=top, wrist=wrist, predictor=predictor,
                            bounds=bounds, offset=offset, step=step,
                            policy_seconds=policy_seconds, max_total_seconds=max_total_seconds,
                            keys=keys,
                        )
                except BaseException as exc:
                    print(f"第 {episode_id} 条异常结束：{exc!r}", flush=True)
                    proc = cam.bridge_state.get("proc")
                    if proc is not None:
                        print(f"相机桥接进程状态：poll={proc.poll()}", flush=True)
                    if cam.log_path.is_file():
                        tail = cam.log_path.read_text(errors="ignore").splitlines()[-12:]
                        if tail:
                            print("相机桥接日志末尾：", flush=True)
                            for log_line in tail:
                                print("  " + log_line, flush=True)
                    camera_failure = (
                        isinstance(exc, TimeoutError) and "相机帧超时" in str(exc)
                        and not record.get("write_attempted")
                    )
                    if camera_failure and camera_restarts < 2:
                        camera_restarts += 1
                        print(
                            f"相机未就绪且未写入任何动作，自动重启相机桥（第 {camera_restarts}/2 次）后重试同一条。",
                            flush=True,
                        )
                        cam.close()
                        time.sleep(3.0)
                        cam = open_camera_session(dataset_dir)
                        continue
                    errors.append({"episode_id": episode_id, "error": repr(exc)})
                    if record.get("write_attempted"):
                        STOP.touch(exist_ok=True)
                    break
                camera_restarts = 0
                if record.get("status") != "complete":
                    print(
                        f"第 {episode_id} 条未正常完成：{record.get('ended_reason')}，"
                        "不计入有效条数；请检查现场后重新准备。",
                        flush=True,
                    )
                    if record.get("write_attempted"):
                        STOP.touch(exist_ok=True)
                        break
                    continue
                outcome = {
                    "toy_in_box": read_prompt_line("是否最终把玩偶放入白盒? [y/n]: ").lower() in ("y", "1", "yes"),
                    "knocked_or_moved": read_prompt_line("是否碰倒/移动玩偶或白盒? [y/n]: ").lower() in ("y", "1", "yes"),
                    "notes": read_prompt_line("备注（可留空）: "),
                }
                record["outcome"] = outcome
                record["valid_positive_candidate"] = bool(
                    outcome["toy_in_box"] and record.get("takeover_start_s") is not None
                    and record.get("status") == "complete"
                )
                _write_json(meta_path, record)
                manifest_path = dataset_dir / "meta" / "manifest.json"
                manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {"episodes": []}
                manifest["episodes"] = [e for e in manifest["episodes"] if e.get("episode_id") != episode_id]
                manifest["episodes"].append({
                    "episode_id": episode_id,
                    "reason": reason,
                    "outcome": outcome,
                    "valid_positive_candidate": record["valid_positive_candidate"],
                    "started_at": record["started_at"],
                    "ended_at": record["ended_at"],
                    "takeover_start_s": record.get("takeover_start_s"),
                    "raw_log": str(raw_path),
                    "meta": str(meta_path),
                })
                manifest["episodes"].sort(key=lambda e: e["episode_id"])
                manifest["updated_at"] = datetime.now().isoformat()
                _write_json(manifest_path, manifest)
                recorded += 1
                print(
                    f"第 {episode_id} 条已保存：接管={record.get('takeover_start_s') is not None}，"
                    f"入盒={outcome['toy_in_box']}，状态={record.get('status')}。",
                    flush=True,
                )
                if recorded < count:
                    read_prompt_line("请复位场景和机械臂到休息位，按回车进入下一条...")
        finally:
            # Restore the safety lock after the collection session ends or aborts.
            cam.close()
            STOP.touch(exist_ok=True)
            print(f"录制会话结束，已写入{recorded}条；STOP_ACT 已重新置位。", flush=True)
        if errors:
            raise RuntimeError(f"本次有 {len(errors)} 条异常：{errors}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--episodes", "--count", dest="count", type=int, default=10)
    parser.add_argument("--policy-seconds", type=float, default=14.0)
    parser.add_argument("--max-total-seconds", type=float, default=30.0)
    parser.add_argument("--reason", default="", help="可选标签；默认 unclassified，留待离线分析")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-only", action="store_true")
    mode.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--episodes 须为正数")
    if not (0 < args.policy_seconds <= 30 and args.max_total_seconds > args.policy_seconds):
        parser.error("时间参数范围错误")
    dataset_dir = args.dataset_dir.resolve()
    if args.check_only:
        preflight_readonly(dataset_dir)
        return
    def interrupt(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupt)
    try:
        execute_collection(
            dataset_dir, args.count, args.policy_seconds, args.max_total_seconds, args.reason
        )
    finally:
        # Even a Ctrl+C during model loading or device setup restores the safety lock.
        STOP.touch(exist_ok=True)


if __name__ == "__main__":
    main()
