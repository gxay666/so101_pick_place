# SO-101 Pick & Place

SO-101 机械臂抓取放置项目的脚本与文档。

## 目录

- `scripts/`：遥操作、数据采集、训练、ACT / SmolVLA 推理与真机部署、审计脚本及自测。
- `doc/`：方案文档、操作指令与项目面试档案。
- `lerobot_local_changes.patch`：对上游 LeRobot 的本地修改补丁（相对默认 `lerobot/` 目录应用）。

## 应用 LeRobot 本地修改

```bash
git clone https://github.com/huggingface/lerobot.git
cd lerobot
git apply ../lerobot_local_changes.patch
```

补丁包含三处改动：ACT 相对动作配置、相对动作处理器管线、记录脚本的重置超时保存选项。

## 说明

训练输出、数据集、预览图像与虚拟环境（`outputs/`、`.venv/`、`lerobot/`）体积较大，未提交到仓库。
