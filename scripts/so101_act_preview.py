"""Read SO-101 joint positions and camera frames without sending torque or motion commands."""
import argparse
import csv
import json
import socket
import subprocess
import sys
import time
from contextlib import ExitStack, contextmanager
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from lerobot.cameras.opencv import OpenCVCamera, OpenCVCameraConfig
from lerobot.cameras.zmq import ZMQCamera, ZMQCameraConfig
from lerobot.motors import Motor, MotorNormMode, SerialMotorsBus
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors
from so101_smooth import make_smoother
from so101_calibrated_range import AXES, calibrated_range, load_calibration, margins

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "outputs/so101/pick_place_50_act"
PORT = Path("/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B8E113373-if00")
WRIST = Path("/dev/v4l/by-id/usb-XHH-260128-A_2M-video-index0")


def available(port):
    with socket.socket() as conn:
        conn.settimeout(0.3)
        return conn.connect_ex(("127.0.0.1", port)) == 0


@contextmanager
def bridge():
    if available(5555):
        yield
        return
    script = ROOT / "scripts/so101_windows_top_camera.py"
    proc = subprocess.Popen([sys.executable, str(script)], start_new_session=True)
    try:
        yield
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def make_bus(timeout_ms=150):
    cal = load_calibration()
    motors = {}
    for i, name in enumerate(AXES, 1):
        if cal[name].id != i:
            raise ValueError(f"校准 ID 不匹配：{name}")
        mode = MotorNormMode.RANGE_0_100 if name == "gripper" else MotorNormMode.DEGREES
        motors[name] = Motor(i, "sts3215", mode)
    bus = SerialMotorsBus(port=str(PORT), motors=motors, calibration=cal)
    bus.default_timeout = timeout_ms
    return bus


@contextmanager
def positions(bus):
    # SOFollower.connect() would configure motors. Only use read operations on the bus.
    bus.connect()
    try:
        if not bus.is_calibrated:
            raise RuntimeError("从臂校准值不匹配，预览退出。")
        def read():
            values = bus.sync_read("Present_Position", num_retry=2)
            state = np.array([values[name] for name in AXES], dtype=np.float32)
            if not np.isfinite(state).all():
                raise ValueError("无效关节状态")
            return state
        yield read
    finally:
        bus.disconnect(disable_torque=False)


def check_devices():
    for path in (PORT, WRIST):
        if not path.is_char_device():
            raise RuntimeError(f"WSL 设备不存在：{path}，请查看遥操作指令中的 USB 附加步骤。")
        if subprocess.run(["fuser", str(path.resolve())], capture_output=True).returncode != 1:
            raise RuntimeError(f"请先停止占用设备的程序：{path}")


def check_passive(bus):
    torque = bus.sync_read("Torque_Enable", normalize=False, num_retry=2)
    if set(torque) != set(AXES) or any(value != 0 for value in torque.values()):
        raise RuntimeError("未确认全部从臂关节扭矩关闭，退出手动只读预览。")


def prepare(images, state):
    batch = {"observation.state": torch.from_numpy(state).unsqueeze(0)}
    for name in ("top", "wrist"):
        im = images[name]
        if im.shape != (480, 640, 3) or im.dtype != np.uint8:
            raise ValueError(f"{name} 需要 640×480 RGB 图像")
        x = torch.from_numpy(np.ascontiguousarray(im)).permute(2, 0, 1)[None]
        batch["observation.images." + name] = x.cuda().float().div_(255)
    return batch


def outside(values, stats):
    return (values < np.asarray(stats["min"])) | (values > np.asarray(stats["max"]))


def display(state, pred, ms, hz, count, stats, bounds, label):
    if sys.stdout.isatty():
        print("\033[2J\033[H", end="")
    warning = "  夹爪预测越界" if not 0 <= pred[-1] <= 100 else ""
    print(f"ACT {label} | 只读预览 | 第 {count} 帧 | {hz:.1f} Hz | 推理 {ms:.1f} ms{warning}")
    print(f"{'joint':<18}{'measured':>11}{'predicted':>12}{'delta':>10}{'margin':>10}")
    actual_margin = margins(state, bounds)
    predicted_margin = margins(pred, bounds)
    state_flag = outside(state, stats["observation.state"])
    action_flag = outside(pred, stats["action"])
    for i, (name, x, y) in enumerate(zip(AXES, state, pred, strict=True)):
        flag = " 实测超出校准范围" if actual_margin[i] < 0 else (" 实测超出示范范围" if state_flag[i] else "")
        flag += " 预测超出校准范围" if predicted_margin[i] < 0 else (" 预测超出示范范围" if action_flag[i] else "")
        print(f"{name:<18}{x:11.2f}{y:12.2f}{y-x:+10.2f}{predicted_margin[i]:+10.2f}{flag}")
    print("前五轴单位为度，夹爪为 0–100。未下发动作。Ctrl+C 退出。", flush=True)


@torch.inference_mode()
def preview(seconds, rerun, relative=False, step=12500, smooth=False, passive=False, motion_window=False,
            start_probe=False, *, model_path: Path | None = None, dataset_root: Path | None = None):
    if (model_path is None) != (dataset_root is None):
        raise ValueError("--model 和 --dataset-root 须一起提供")
    if model_path is not None and (not passive or smooth or start_probe):
        raise ValueError("指定模型仅支持被动原始预测预览")
    if start_probe and (not passive or not relative or step != 11250 or smooth):
        raise ValueError("起步诊断只支持相对版 11250 步的被动预览")
    if motion_window and (not passive or smooth):
        raise ValueError("运动触发仅用于手动只读原始记录")
    if smooth and (not relative or step != 11250):
        raise ValueError("平滑预览仅适用于相对版第 11250 步")
    check_devices()
    if rerun and not available(9876):
        raise RuntimeError("请先启动 Rerun，或去掉 --rerun 使用终端预览。")
    data = dataset_root if dataset_root is not None else DATA
    meta = json.loads((data / "meta/info.json").read_text())
    stats = json.loads((data / "meta/stats.json").read_text())
    for key in ("observation.state", "action"):
        if meta["features"][key]["names"] != [m + ".pos" for m in AXES]:
            raise ValueError("关节顺序不匹配")
    torch.set_num_threads(4)
    label = f"{step} 步 " + ("相对动作" if relative else "绝对动作")
    run = "so101_act_50_relative" if relative else "so101_act_50"
    if model_path is None:
        model = ROOT / "outputs/train" / run / f"checkpoints/{step:06d}/pretrained_model"
    else:
        model = model_path.resolve()
        label = f"{model}（原始预测）"
    print(f"加载 ACT {label}，仅读取设备状态，不发送动作。", flush=True)
    policy = ACTPolicy.from_pretrained(model, local_files_only=True, strict=True).eval()
    if policy.config.use_relative_actions != relative:
        raise ValueError("模型的动作表示与命令参数不一致")
    pre, post = make_pre_post_processors(policy.config, pretrained_path=model)

    def predict(images, state):
        chunks = policy.predict_action_chunk(pre(prepare(images, state)))
        if start_probe:
            y = post(chunks).cpu().numpy()
            if y.shape != (1,100,6) or not np.isfinite(y).all():
                raise ValueError("动作块无效")
            return y[0]
        y = post(chunks[:, 0]).cpu().numpy()
        if y.shape != (1, 6) or not np.isfinite(y).all():
            raise ValueError("模型输出无效")
        return y[0]

    dummy = np.zeros((480, 640, 3), dtype=np.uint8)
    predict({"top": dummy, "wrist": dummy}, np.zeros(6, dtype=np.float32))
    check_devices()
    with ExitStack() as stack:
        if rerun:
            from lerobot.utils.rerun_visualization import init_rerun, log_rerun_data, shutdown_rerun
            init_rerun("ACT read-only preview", ip="127.0.0.1", port=9876)
            stack.callback(shutdown_rerun)
        bus = make_bus()
        bounds = calibrated_range(bus.calibration)
        if smooth:
            cfg = json.loads((model.parents[2] / "correction_011250.json").read_text())
            filt = make_smoother(bounds, cfg)
            previous_end = None
        read = stack.enter_context(positions(bus))
        if passive:
            check_passive(bus)
        stack.enter_context(bridge())
        top = ZMQCamera(ZMQCameraConfig(server_address="127.0.0.1", camera_name="top",
                                        width=640, height=480, fps=30, timeout_ms=1500))
        top.connect(warmup=False)
        stack.callback(top.disconnect)
        top.async_read(timeout_ms=12000)
        wrist = OpenCVCamera(OpenCVCameraConfig(index_or_path=WRIST, width=640, height=480, fps=30, fourcc="MJPG"))
        wrist.connect()
        stack.callback(wrist.disconnect)
        folder = ROOT / "outputs/preview"
        folder.mkdir(parents=True, exist_ok=True)
        prefix = "act_relative" if relative else "act"
        if model_path is not None:
            prefix += "_custom"
        if smooth:
            prefix += "_smooth"
        if passive:
            prefix += "_passive"
            check_passive(bus)
        if start_probe:
            prefix += "_start"
        path = folder / datetime.now().strftime(f"{prefix}_{step:06d}_%Y%m%d_%H%M%S_%f.csv")
        log = stack.enter_context(path.open("x", newline=""))
        writer = csv.writer(log)
        keys = ["state","pred","delta","margin"]
        if smooth:
            keys.extend(["smooth","smooth_margin"])
        extra = [f"elbow_{j}" for j in range(1,31)] if start_probe else []
        writer.writerow(["seconds","infer_ms"] + [f"{key}.{m}" for key in keys for m in AXES] + extra)
        start = time.perf_counter()
        last_print = -1
        motion_start = None
        n = 0
        flagged = np.zeros(len(AXES), dtype=int)
        violations = np.zeros(len(AXES), dtype=int)
        latencies = []
        try:
            while time.perf_counter() - start < seconds:
                # Require a new frame on both streams. No stale-frame fallback.
                top.async_read(timeout_ms=250)
                wrist.async_read(timeout_ms=250)
                if passive and n % 15 == 0:
                    check_passive(bus)
                state = read()
                frames = {"top": top.read_latest(max_age_ms=150), "wrist": wrist.read_latest(max_age_ms=150)}
                t = time.perf_counter()
                prediction = predict(frames, state)
                pred = prediction[0] if start_probe else prediction
                end = time.perf_counter()
                ms = (end-t)*1000
                n += 1
                flagged += outside(pred, stats["action"])
                margin = margins(pred, bounds)
                violations += margin < 0
                latencies.append(ms)
                row = [end-start, ms, *state, *pred, *(pred-state), *margin]
                if start_probe:
                    row.extend(prediction[1:31,2])
                if smooth:
                    dt = end-previous_end if previous_end is not None else 1/30
                    try:
                        candidate = filt.update(pred, state, dt)
                    except ValueError:
                        writer.writerow(row + [""]*12)
                        raise
                    previous_end = end
                    row.extend([*candidate, *margins(candidate, bounds)])
                writer.writerow(row)
                if motion_window:
                    if n == 1:
                        initial = state.copy()
                    elif motion_start is None and abs(state[:5]-initial[:5]).max() > 1:
                        motion_start = end
                        print("已检测到关节变化，继续记录 15 秒", flush=True)
                    if motion_start is not None and end-motion_start >= 15:
                        break
                if passive and n == 1:
                    print("只读就绪", path, flush=True)
                if end-last_print >= (2 if passive else .25):
                    display(state, pred, ms, n/(end-start) if n > 1 else 0, n, stats, bounds, label)
                    if smooth:
                        print("平滑候选（只读）", np.round(candidate, 3), flush=True)
                    last_print = end
                    log.flush()
                if rerun:
                    log_rerun_data({**frames, **dict(zip(AXES,state))}, dict(zip(AXES,pred)), compress_images=True)
        finally:
            if n:
                print(f"平均 {n/(time.perf_counter()-start):.1f} Hz，推理中位数 {np.median(latencies):.1f} ms")
                print("预测超出训练示范范围的帧数", dict(zip(AXES,flagged.tolist())))
                print("预测超出从臂校准范围的帧数", dict(zip(AXES,violations.tolist())))
            print(f"共 {n} 帧，数值日志保存到 {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=30)
    parser.add_argument("--rerun", action="store_true")
    parser.add_argument("--start-probe", action="store_true", help="只读记录未来 30 步肘角")
    parser.add_argument("--motion-window", action="store_true", help="在总时限内，首次偏离起点超过一度后再记录 15 秒")
    parser.add_argument("--passive", action="store_true", help="手动只读预览，检查六轴扭矩均关闭")
    parser.add_argument("--smooth", action="store_true", help="额外记录平滑候选，仍然不写电机")
    parser.add_argument("--relative", action="store_true", help="预览相对动作模型还原后的绝对目标")
    parser.add_argument("--step", type=int, choices=range(1250, 12501, 1250), default=12500)
    parser.add_argument("--model", type=Path, help="本地 pretrained_model 目录，须使用 --passive")
    parser.add_argument("--dataset-root", type=Path, help="原始示范目录，提供绝对动作的参考范围")
    args = parser.parse_args()
    if not np.isfinite(args.seconds) or args.seconds <= 0:
        parser.error("--seconds must be positive and finite")
    try:
        preview(args.seconds, args.rerun, args.relative, args.step, args.smooth, args.passive,
                args.motion_window, args.start_probe, model_path=args.model, dataset_root=args.dataset_root)
    except KeyboardInterrupt:
        print("预览已停止。")
