#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1
if [[ "${1:-}" == "resume" && $# == 1 ]]; then
  config="$PWD/outputs/train/so101_act_50_relative/checkpoints/last/pretrained_model/train_config.json"
  [[ -f "$config" ]] || { echo "找不到续训检查点" >&2; exit 1; }
  .venv/bin/lerobot-train --config_path="$config" --resume=true 2>&1 | tee -a outputs/train/so101_act_50_relative.log
  exit
fi
if [[ $# != 0 || -e outputs/train/so101_act_50_relative ]]; then
  echo "请检查参数和已有目录。若中断后续训，使用 bash scripts/so101_train_relative.sh resume" >&2
  exit 1
fi
mkdir -p outputs/train
.venv/bin/python scripts/so101_prepare_relative.py
.venv/bin/lerobot-train \
  --dataset.repo_id=local/pick_place_50_relative \
  --dataset.root="$PWD/outputs/so101/pick_place_50_relative" \
  --dataset.episodes='[0,1,2,3,5,6,7,8,10,11,12,13,15,16,17,18,20,21,22,23,25,26,27,28,30,31,32,33,35,36,37,38,40,41,42,43,45,46,47,48,4,9,14,19,24,29,34,39,44,49]' \
  --dataset.eval_split=0.2 \
  --dataset.video_backend=torchcodec \
  --policy.type=act \
  --policy.use_relative_actions=true \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --output_dir="$PWD/outputs/train/so101_act_50_relative" \
  --job_name=so101_act_50_relative \
  --batch_size=4 \
  --num_workers=2 \
  --steps=12500 \
  --log_freq=50 \
  --eval_steps=1250 \
  --save_freq=1250 \
  --trackio.enable=false 2>&1 | tee -a outputs/train/so101_act_50_relative.log
