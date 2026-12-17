#!/usr/bin/env bash
# Run one group via the official recorder. No argument just reports progress.
set -euo pipefail
cd "$(dirname "$0")/.."
trial=pick_place_50
dataset_root="$PWD/outputs/so101/$trial"

count=$(.venv/bin/python - "$dataset_root" <<'CHECK'
from collections import Counter
import json
from pathlib import Path
import sys
import pyarrow.parquet as pq

root = Path(sys.argv[1])
info = json.loads((root / "meta/info.json").read_text())
n = info["total_episodes"]
episodes = pq.read_table(root / "meta/episodes").sort_by("episode_index")
data = pq.read_table(root / "data", columns=["episode_index"])
tasks = pq.read_table(root / "meta/tasks.parquet")["task"].to_pylist()
if not (20 <= n <= 50 and info["fps"] == 30
        and tasks == ["Pick up the toy and place it in the white box."]
        and episodes["episode_index"].to_pylist() == list(range(n))
        and sum(episodes["length"].to_pylist()) == len(data) == info["total_frames"]
        and Counter(data["episode_index"].to_pylist()) == dict(enumerate(episodes["length"].to_pylist()))):
    sys.exit("数据集条数、编号或配置不一致，请先检查录制结果。")
print(n)
CHECK
)
echo "已保存 $count / 50 条。"
if (( count == 50 )); then
  echo '已达到目标，请回看检查。'
  exit 0
elif (( count < 30 )); then
  group=left; end=30; position=左侧
elif (( count < 40 )); then
  group=right; end=40; position=右侧
else
  group=front; end=50; position=前方
fi
remaining=$((end-count))
echo "下一组为原点$position，编号 $count 至 $((end-1))，还需 $remaining 条。"
if (( $# == 0 )); then
  echo "准备好后运行 bash scripts/so101_record_50.sh $group"
  exit 0
fi
if (( $# != 1 )) || [[ "$1" != "$group" ]]; then
  echo "组别不匹配，未启动录制。请核对玩偶起点。" >&2
  exit 2
fi

exec .venv/bin/lerobot-record \
  --robot.type=so101_follower \
  --robot.port=/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B8E113373-if00 \
  --robot.id=so101_follower \
  --robot.cameras='{top: {type: zmq, server_address: "127.0.0.1", port: 5555, camera_name: top, width: 640, height: 480, fps: 30, timeout_ms: 500}, wrist: {type: opencv, index_or_path: "/dev/v4l/by-id/usb-XHH-260128-A_2M-video-index0", width: 640, height: 480, fps: 30, fourcc: MJPG}}' \
  --teleop.type=so101_leader \
  --teleop.port=/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B79016853-if00 \
  --teleop.id=so101_leader \
  --display_data=true \
  --display_ip=127.0.0.1 \
  --display_port=9876 \
  --play_sounds=false \
  --dataset.repo_id="local/$trial" \
  --dataset.root="$dataset_root" \
  --dataset.no_stamp=true \
  --dataset.push_to_hub=false \
  --resume=true \
  --dataset.num_episodes="$remaining" \
  --dataset.single_task='Pick up the toy and place it in the white box.' \
  --dataset.streaming_encoding=true \
  --dataset.encoder_threads=2
