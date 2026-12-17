"""Independent SO-101 collection. Only 'record' opens hardware, only 'train' launches ACT."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / ".venv/bin"
DATA = ROOT / "outputs/so101/pick_place_v2"
TASK = "Pick up the toy and place it in the white box."
LEADER = "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B79016853-if00"
FOLLOWER = "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B8E113373-if00"
WRIST = "/dev/v4l/by-id/usb-XHH-260128-A_2M-video-index0"


def check(root):
    from so101_calibrated_range import AXES, calibrated_range, load_calibration

    meta = json.loads((root / "meta/info.json").read_text())
    eps = pq.read_table(root / "meta/episodes").sort_by("episode_index").to_pylist()
    tasks = pq.read_table(root / "meta/tasks.parquet")["task"].to_pylist()
    table = pq.read_table(root / "data").sort_by("index")
    if (not eps or tasks != [TASK] or meta["fps"] != 30 or len(eps) != meta["total_episodes"]
            or len(table) != meta["total_frames"] or not np.array_equal(table["index"], np.arange(len(table)))):
        raise ValueError("Dataset index, task or frame rate mismatch")
    bounds = calibrated_range(load_calibration())
    for key in ("action", "observation.state"):
        x = np.asarray(table[key].to_pylist())
        if (meta["features"][key]["names"] != [name+".pos" for name in AXES]
                or not np.isfinite(x).all() or (x < bounds[0] - 1e-4).any() or (x > bounds[1] + 1e-4).any()):
            raise ValueError(f"Check {key} and calibration before continuing")
    start = 0
    for i, ep in enumerate(eps):
        n = ep["length"]
        t = table.slice(start, n)
        if (ep["episode_index"] != i or n <= 0 or ep["dataset_from_index"] != start
                or ep["dataset_to_index"] != start+n or not np.all(t["episode_index"].to_numpy() == i)
                or not np.array_equal(t["frame_index"], np.arange(n))
                or not np.allclose(t["timestamp"], np.arange(n)/30, atol=.001)):
            raise ValueError(f"Episode {i} index/timing mismatch")
        for cam in ("top", "wrist"):
            key = "videos/observation.images."+cam
            video = root/key/f"chunk-{ep[key+'/chunk_index']:03d}/file-{ep[key+'/file_index']:03d}.mp4"
            if (not video.is_file() or not video.stat().st_size or
                    round(30*ep[key+"/to_timestamp"])-round(30*ep[key+"/from_timestamp"]) != n):
                raise ValueError(f"Episode {i} video metadata mismatch: {cam}")
        start += n
    if start != len(table):
        raise ValueError("Unexpected extra rows")
    starts = x[[ep["dataset_from_index"] for ep in eps]]
    print(f"{len(eps)} 条，{len(table)} 帧。起点最小、中位、最大值", flush=True)
    print(np.percentile(starts, [0, 50, 100], axis=0).round(2))
    return eps, table, meta["features"]


def record_command(count, resume):
    cameras = ('{top: {type: zmq, server_address: "127.0.0.1", port: 5555, camera_name: top, '
               'width: 640, height: 480, fps: 30, timeout_ms: 500}, wrist: {type: opencv, '
               f'index_or_path: "{WRIST}", width: 640, height: 480, fps: 30, fourcc: MJPG}}}}')
    return [str(BIN/"lerobot-record"), "--robot.type=so101_follower", f"--robot.port={FOLLOWER}",
            "--robot.id=so101_follower", f"--robot.cameras={cameras}", "--teleop.type=so101_leader",
            f"--teleop.port={LEADER}", "--teleop.id=so101_leader", "--display_data=true",
            "--display_ip=127.0.0.1", "--display_port=9876", "--play_sounds=false",
            "--save_on_reset_timeout=true",
            f"--dataset.repo_id=local/{DATA.name}", f"--dataset.root={DATA}", "--dataset.no_stamp=true",
            "--dataset.push_to_hub=false", "--dataset.fps=30", f"--resume={str(resume).lower()}",
            f"--dataset.num_episodes={count}", f"--dataset.single_task={TASK}",
            "--dataset.streaming_encoding=true", "--dataset.encoder_threads=2"]


def train_stats(eps, table, features):
    from lerobot.datasets.compute_stats import aggregate_stats, compute_relative_action_stats
    from lerobot.datasets.io_utils import cast_stats_to_numpy
    from lerobot.utils.utils import unflatten_dict

    n = len(eps)
    if n < 5 or n % 5:
        raise ValueError("当前按每五条留一条验证，请先补齐这一批")
    val = list(range(4, n, 5))
    train = [i for i in range(n) if i not in val]
    stats = aggregate_stats([cast_stats_to_numpy(unflatten_dict(eps[i])["stats"]) for i in train])
    rows = table.filter(np.isin(table["episode_index"].to_numpy(), train))
    data = rows.select(["action", "observation.state", "episode_index"]).to_pydict()
    for key in ("action", "observation.state"):
        np.testing.assert_allclose(stats[key]["mean"], np.mean(data[key], 0), atol=1e-5)
    relative = compute_relative_action_stats(data, features, 100, exclude_joints=["gripper"])
    for key, value in relative.items():
        if key in stats["action"] and np.shape(value) == (6,):
            stats["action"][key][:5] = value[:5]
    return stats, train+val


def train(checked, steps):
    from lerobot.datasets.io_utils import write_stats

    stats, order = train_stats(*checked)
    name = f"so101_act_v2_{len(order)}_{steps}"
    out = ROOT/"outputs/train"/name
    view = DATA.with_name(f"{DATA.name}_relative_{len(order)}_{steps}")
    if out.exists() or view.exists():
        raise SystemExit(f"保留已有训练或数据副本，请检查 {out} 和 {view}")
    with TemporaryDirectory(dir=DATA.parent) as tmp:
        stage = Path(tmp)/view.name
        shutil.copytree(DATA, stage)
        write_stats(stats, stage)
        stage.rename(view)
    subprocess.run([str(BIN/"lerobot-train"), f"--dataset.repo_id=local/{view.name}",
                    f"--dataset.root={view}", f"--dataset.episodes={json.dumps(order)}",
                    "--dataset.eval_split=0.2", "--dataset.video_backend=torchcodec", "--policy.type=act",
                    "--policy.use_relative_actions=true", "--policy.chunk_size=100", "--policy.device=cuda",
                    "--policy.push_to_hub=false", f"--output_dir={out}", f"--job_name={name}",
                    "--batch_size=4", "--num_workers=2", f"--steps={steps}", "--log_freq=50",
                    f"--eval_steps={min(1250,steps)}", f"--save_freq={min(2500,steps)}",
                    "--trackio.enable=false"], cwd=ROOT, env={**os.environ, "HF_HUB_OFFLINE":"1"}, check=True)


@contextmanager
def recording_services():
    from so101_act_preview import bridge, available

    viewer = None
    with bridge():
        try:
            if not available(9876):
                # The Python launcher leaves its child listening when terminated.
                import rerun_cli.__main__ as cli
                binary = Path(cli.__file__).with_name("rerun")
                viewer = subprocess.Popen([str(binary), "--serve-web", "--bind", "127.0.0.1",
                                           "--port", "9876", "--web-viewer-port", "9090",
                                           "--renderer", "webgl"], start_new_session=True)
                deadline = time.monotonic()+15
                while not (available(9876) and available(9090)):
                    if viewer.poll() is not None or time.monotonic() > deadline:
                        raise RuntimeError("Rerun 启动失败")
                    time.sleep(.2)
            print("http://127.0.0.1:9090/?url=rerun%2Bhttp%3A%2F%2F127.0.0.1%3A9876%2Fproxy", flush=True)
            yield
        finally:
            if viewer is not None and viewer.poll() is None:
                viewer.terminate()
                try:
                    viewer.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    viewer.kill()
                    viewer.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["check", "record", "train"], nargs="?", default="check")
    parser.add_argument("--count", type=int, default=5, help="本次新增条数")
    parser.add_argument("--steps", type=int, help="本次从头训练总步数")
    args = parser.parse_args()
    if DATA.is_symlink():
        parser.error("不使用链接目录录制")
    checked = check(DATA) if DATA.exists() else None
    if args.mode == "record":
        if args.count < 1:
            parser.error("新增条数须为正数")
        missing = [p for p in (LEADER, FOLLOWER, WRIST) if not Path(p).is_char_device()]
        if missing:
            raise SystemExit(f"设备未接入 WSL，未启动录制 {missing}")
        from so101_v2_preflight import main as preflight
        with recording_services():
            preflight()
            subprocess.run(record_command(args.count, checked is not None), cwd=ROOT, check=True)
        check(DATA)
    elif args.mode == "train":
        if checked is None or not args.steps or args.steps < 1:
            parser.error("需要新数据和正数 --steps")
        train(checked, args.steps)
    elif checked is None:
        print(f"新数据集尚未创建，未连接设备。路径 {DATA}")


if __name__ == "__main__":
    main()
