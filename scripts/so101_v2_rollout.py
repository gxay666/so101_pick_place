"""Run one supervised V2 ACT or SmolVLA trial. Rejected targets end the trial."""

import argparse
from contextlib import ExitStack
from datetime import datetime
import json
import signal
import time

import cv2
import numpy as np
import torch
from torchcodec.decoders import VideoDecoder

from so101_act_preview import (
    ACTPolicy, OpenCVCamera, OpenCVCameraConfig, ROOT, WRIST, ZMQCamera,
    ZMQCameraConfig, bridge, check_devices, check_passive, make_bus,
    make_pre_post_processors, positions, prepare,
)
from so101_calibrated_range import AXES, calibrated_range, margins
from so101_check_bc import limits
from so101_deploy import STOP, guard, scene_difference, shutdown
from so101_elbow_probe import read_raw
from so101_short_loop import fresh_pair
from so101_v2 import DATA, check
import so101_smolvla_control as smol

MODEL = ROOT / "outputs/train/so101_act_v2_20_5000/checkpoints/006250/pretrained_model"
# Similarity transform from the current top view to the training framing, fitted with SIFT
# matches against the 16 training start frames (rotation ~1.3 deg, translation ~(-14, +6) px).
TOP_ALIGN = np.array([[1.0133, 0.0223, -14.4079],
                      [-0.0223, 1.0133, 6.1087]], dtype=np.float64)


def align_top(image):
    return cv2.warpAffine(image, TOP_ALIGN, (image.shape[1], image.shape[0]),
                          flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))


def retry_start(record, age, first_target):
    # Leave 20 ms for initial position verification, torque enable and first write.
    if not first_target or record["write_attempted"] or age <= 0.100:
        return False
    retries = record.setdefault("startup_discards", [])
    retries.append(dict(record["last_decision"], age_at_check_ms=age * 1000))
    if len(retries) >= 4:
        raise TimeoutError("连续四次首帧决策超过 100 ms，未启动电机")
    return True


def checked_target(target, measured, previous, bounds, offset, step):
    if (margins(measured, bounds) < 0).any():
        raise RuntimeError("实测关节位置超出校准范围")
    checks = (
        ("目标超出校准范围", margins(target, bounds) < 0),
        ("目标与实测位置差过大", np.abs(target - measured) > offset),
        ("相邻目标跳变过大", np.abs(target - previous) > step),
    )
    for message, failed in checks:
        if failed.any():
            axes = ", ".join(np.array(AXES)[failed])
            raise RuntimeError(f"{message}：{axes}")
    return dict(zip(AXES, target.tolist(), strict=True))


def scene_references(episodes, training_ids):
    key = "videos/observation.images.top"
    decoders = {}
    references = {}
    for i in training_ids:
        episode = episodes[i]
        video = DATA / key / (
            f"chunk-{episode[key+'/chunk_index']:03d}/file-{episode[key+'/file_index']:03d}.mp4"
        )
        if video not in decoders:
            decoders[video] = VideoDecoder(str(video), dimension_order="NHWC", num_ffmpeg_threads=2)
        references[i] = decoders[video][round(30 * episode[key + "/from_timestamp"])].numpy()
    return references


def select_reference(top, references, record):
    # Scene matching is recorded for diagnostics only; mismatched framing no longer blocks a trial.
    candidates = []
    for episode, image in references.items():
        left, full = scene_difference(top, image)
        candidates.append({"episode": episode, "left": left, "full": full})
    record["scene_candidates"] = candidates
    row = min(candidates, key=lambda x: (x["left"], x["full"]))
    record["scene_reference"] = row
    return references[row["episode"]]


@torch.inference_mode()
def run(seconds, record, *, execute, smolvla=False):
    if execute:
        guard()
    check_devices()
    episodes, table, _ = check(DATA)
    model = smol.MODEL if smolvla else MODEL
    model_config = json.loads((model / "train_config.json").read_text())["dataset"]
    validation = model_config["episodes"][-4:]
    if len(episodes) != 20 or validation != [4, 9, 14, 19]:
        raise RuntimeError("数据与模型划分不符")
    state, action = [np.asarray(table[k].to_pylist()) for k in ("observation.state", "action")]
    _, _, offset, step = limits(state, action, table["episode_index"].to_numpy(), validation)
    references = scene_references(episodes, model_config["episodes"][:-4])
    torch.set_num_threads(4)
    dummy = np.zeros((480, 640, 3), dtype=np.uint8)
    sample = prepare({"top": dummy, "wrist": dummy}, np.zeros(6, dtype=np.float32))
    if smolvla:
        queue = smol.Queue()
        predictor = smol.Predictor()
        predictor(sample, verify=True)
    else:
        policy = ACTPolicy.from_pretrained(MODEL, local_files_only=True, strict=True).eval()
        if not policy.config.use_relative_actions:
            raise RuntimeError("模型未启用相对动作")
        pre, post = make_pre_post_processors(policy.config, pretrained_path=MODEL)
        post(policy.predict_action_chunk(pre(sample))[:, 0])

    with ExitStack() as stack:
        if execute:
            guard()
        bus = make_bus()
        read = stack.enter_context(positions(bus))
        check_passive(bus)
        if any(read_raw(bus, "Status")) or any(read_raw(bus, "Operating_Mode")):
            raise RuntimeError("电机状态或工作模式异常")
        bounds = calibrated_range(bus.calibration)
        stack.enter_context(bridge())
        top = ZMQCamera(ZMQCameraConfig(server_address="127.0.0.1", camera_name="top",
                                       width=640, height=480, fps=30, timeout_ms=1500))
        top.connect(warmup=False)
        stack.callback(top.disconnect)
        top.async_read(timeout_ms=12000)
        wrist = OpenCVCamera(OpenCVCameraConfig(index_or_path=WRIST, width=640, height=480,
                                               fps=30, fourcc="MJPG"))
        wrist.connect()
        stack.callback(wrist.disconnect)
        last_frames = [0.0, 0.0]
        scene, _ = fresh_pair(top, wrist, last_frames)
        scene["top"] = align_top(scene["top"])
        reference = select_reference(scene["top"], references, record)
        origin = read_raw(bus, "Present_Position")
        previous = read()
        first_target = True
        if smolvla:
            # Camera startup can leave the GPU idle for seconds after graph capture.
            record["warmup_ms"] = []
            for _ in range(2):
                if execute:
                    guard()
                warm = time.perf_counter()
                predictor(sample)
                record["warmup_ms"].append(1000 * (time.perf_counter() - warm))
            # Require both camera timestamps to advance beyond warmup.
            last_frames[:] = [time.perf_counter()] * 2
        start = time.perf_counter()
        while time.perf_counter() - start < seconds:
            if execute:
                guard()
            tick = time.perf_counter()
            frames, stamps = fresh_pair(top, wrist, last_frames)
            frames["top"] = align_top(frames["top"])
            received = time.perf_counter()
            measured = read()
            if any(read_raw(bus, "Status")) or max(map(abs, read_raw(bus, "Present_Current"))) > 120:
                raise RuntimeError("电机故障或电流超出试验限制")
            if read_raw(bus, "Torque_Enable") != [0 if first_target else 1] * len(AXES):
                raise RuntimeError("电机扭矩状态异常")
            if smolvla:
                before_predict = time.perf_counter()
                try:
                    raw = queue.next(measured, lambda: predictor(prepare(frames, measured)),
                                     observation_time=min(stamps), raw_limit=None)
                    target = smol.constrain(raw, measured, previous, bounds, offset, step)
                finally:
                    record["last_decision"] = dict(queue.info, state=measured.tolist(),
                                                   camera_age_ms=[1000*(received-t) for t in stamps],
                                                   motor_reads_ms=1000*(before_predict-received),
                                                   frame_age_ms=1000*(time.perf_counter()-min(stamps)))
            else:
                before_predict = time.perf_counter()
                predicted = post(policy.predict_action_chunk(
                    pre(prepare(frames, measured)))[:, 0]).cpu().numpy()[0]
                target = smol.constrain(predicted, measured, previous, bounds, offset, step)
                record["last_decision"] = dict(
                    index=0, raw=predicted.tolist(), state=measured.tolist(),
                    infer_ms=1000*(time.perf_counter()-before_predict),
                    camera_age_ms=[1000*(received-t) for t in stamps],
                    motor_reads_ms=1000*(before_predict-received),
                    frame_age_ms=1000*(time.perf_counter()-min(stamps)))
            try:
                goal = checked_target(target, measured, previous, bounds, offset, offset if first_target else step)
            except (RuntimeError, ValueError):
                record["rejected_target"] = {
                    "seconds": time.perf_counter() - start,
                    "measured": measured.tolist(),
                    "predicted": np.where(np.isfinite(target), target, None).tolist(),
                    "last_target": previous.tolist(),
                }
                raise
            if smolvla and retry_start(record, time.perf_counter() - min(stamps), first_target):
                queue = smol.Queue()
                last_frames[:] = [time.perf_counter()] * 2
                continue
            if time.perf_counter() - min(stamps) > 0.12:
                age_ms = (time.perf_counter() - min(stamps)) * 1000
                infer_ms = queue.info.get("infer_ms", 0) if smolvla else None
                detail = f"，推理 {infer_ms:.1f} ms" if smolvla else ""
                raise TimeoutError(f"相机帧过旧，帧龄 {age_ms:.1f} ms{detail}，已发送 {len(record['samples'])} 步")
            if time.perf_counter() - start >= seconds:
                break
            if first_target:
                if read_raw(bus, "Present_Position") != origin:
                    raise RuntimeError("起点姿态发生变化")
                record["scene_before_first_target"] = dict(zip(
                    ("left", "full"), scene_difference(frames["top"], reference), strict=True
                ))
                if smolvla and retry_start(record, time.perf_counter() - min(stamps), first_target):
                    queue = smol.Queue()
                    last_frames[:] = [time.perf_counter()] * 2
                    continue
                if not execute:
                    record["checked_target"] = goal
                    print("场景和首个目标通过只读检查", record["scene_reference"], flush=True)
                    return
                guard()
                stack.callback(shutdown, bus)
                record["write_attempted"] = True
                # Reset retained servo targets before enabling torque.
                bus.sync_write("Goal_Position", dict(zip(AXES, origin, strict=True)), normalize=False)
                if read_raw(bus, "Goal_Position") != origin:
                    raise RuntimeError("初始目标回读不一致")
                guard()
                bus.enable_torque(num_retry=2)
                first_target = False
            guard()
            if time.perf_counter() - min(stamps) > 0.12:
                raise TimeoutError("写入前相机帧过旧")
            bus.sync_write("Goal_Position", goal, num_retry=2)
            record["samples"].append({"seconds": time.perf_counter() - start,
                                      "state": measured.tolist(), "target": target.tolist()})
            record["samples"][-1].update(record["last_decision"])
            if smolvla:
                record["samples"][-1]["gpu_warmup"] = predictor.warm_if_idle(queue.info["index"])
            previous = target
            time.sleep(max(0.0, tick + 1/30 - time.perf_counter()))
        if first_target and smolvla:
            raise TimeoutError("试验时间内未取得有效首目标")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--check-only", action="store_true")
    parser.add_argument("--seconds", type=float, default=14)
    parser.add_argument("--smolvla", action="store_true")
    args = parser.parse_args()
    if not 0 < args.seconds <= 14:
        parser.error("--seconds 须在 (0, 14] 内")
    if args.execute:
        guard()

    def interrupt(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    label = "smolvla_001000" if args.smolvla else "act_006250"
    path = ROOT / "outputs/preview" / datetime.now().strftime(f"v2_{label}_trial_%Y%m%d_%H%M%S_%f.json")
    record = {"model": str(smol.MODEL if args.smolvla else MODEL), "write_attempted": False, "samples": []}
    with path.open("x") as log:
        print(path, flush=True)
        try:
            run(args.seconds, record, execute=args.execute, smolvla=args.smolvla)
        except BaseException as exc:
            record["error"] = repr(exc)
            if record["write_attempted"]:
                STOP.touch(exist_ok=True)
            raise
        finally:
            json.dump(record, log, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
