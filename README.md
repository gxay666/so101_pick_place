# SO-101 双视角抓取与放置

用 SO-101 主臂遥操作从臂，采集顶视和腕部视频，训练 ACT 抓起桌面玩偶、放入白盒、松爪并撤离。本文以 **V2 相对动作 ACT** 为主线。模型每次预测 100 步，前五轴以动作块起始姿态为基准预测角度偏移，夹爪预测绝对开度。

| 想做什么 | 需要准备什么 | 从哪里开始 |
| --- | --- | --- |
| 验证代码和补丁 | Linux 或 WSL2、Python 3.12，无需机械臂或 GPU | [安装与自测](#setup) |
| 采集新示范 | Windows + WSL2、已装配的主从臂、两路相机 | [设备与录制](#record) |
| 训练和离线评估 | V2 数据、采集时的从臂校准文件、CUDA GPU | [训练与评估](#train) |

**复现范围**　仓库提供脚本、文档和 LeRobot 补丁。原始示范、校准文件、训练权重和日志均未发布。新环境可以直接跑自测，完整实验需要自行采集数据。历史 V2 的 20 条示范共 7013 帧，遥操作入盒 20/20。纯 ACT 的一次真机试验入盒 0/1。离线误差和遥操作结果都不能代表自主抓放成功率。其他试次见[项目面试档案](doc/SO101_项目面试档案.md)。

<a id="setup"></a>
## 1. 安装与自测

以下 Bash 命令从 Ubuntu / WSL2 执行，先安装 Git 和 [uv](https://docs.astral.sh/uv/)。克隆后始终在项目根目录操作。脚本按相对位置查找根目录下的 `.venv/bin/`。

```bash
git clone https://gitee.com/gxay/so101_pick_place.git
cd so101_pick_place
sudo apt-get update
sudo apt-get install -y ffmpeg psmisc
git clone https://github.com/huggingface/lerobot.git lerobot
git -C lerobot checkout --detach 56d1c5b1829bb3f06e719f1bd80441bb117de77d
git -C lerobot apply --check ../lerobot_local_changes.patch
git -C lerobot apply ../lerobot_local_changes.patch
mkdir -p outputs/preview
touch outputs/preview/STOP_ACT
```

补丁只应用一次，涉及 ACT 配置、动作转换和录制复位超时后的保存逻辑。用上游锁文件创建环境，包含训练、录制、Feetech 电机和 ZMQ 相机依赖。

```bash
UV_PROJECT_ENVIRONMENT="$PWD/.venv" uv sync --directory lerobot --python 3.12 \
  --frozen --no-dev --extra training --extra core_scripts --extra feetech --extra pyzmq-dep
.venv/bin/python -m unittest discover -s scripts -p 'test_so101_relative.py'
.venv/bin/python scripts/so101_v2.py check
```

预期看到 `Ran 4 tests` 和 `OK`。首次运行 `check` 会提示“新数据集尚未创建，未连接设备”。它只读本地文件。全量测试中的部分用例（如 `test_so101_v2.py`）依赖未发布的第一轮 50 条示范，不能用作新环境验收。

<a id="record"></a>
## 2. 设备与录制

### 2.1 对照自己的设备修改配置

原实验使用 WSL2 访问主从臂串口和腕部相机，Windows 通过 DirectShow 读取顶视相机并桥接到本机 ZMQ。两路均为 640 × 480、30 FPS。原生 Linux 采集需另行适配顶视桥。

1. Windows 安装 usbipd-win 和 Python。用提供给相机桥的 Windows Python 执行 `python -m pip install opencv-python cv2-enumerate-cameras`。
2. 在 PowerShell 执行 `usbipd list`。逐个确认主臂、从臂、腕部相机的 BUSID。首次共享时在管理员终端执行 `usbipd bind --busid <BUSID>`，随后执行 `usbipd attach --wsl --busid <BUSID>`。顶视相机留在 Windows。
3. 在 WSL 执行 `ls -l /dev/serial/by-id/ /dev/v4l/by-id/`，确认当前用户有设备读写权限。按下表修改本机配置，重新插拔后复核设备身份。

| 文件 | 需要核对的值 |
| --- | --- |
| [so101_v2.py](scripts/so101_v2.py) | `LEADER` 主臂串口、`FOLLOWER` 从臂串口、`WRIST` 腕部相机的 `video-index0` 路径。腕部需支持 MJPG |
| [so101_windows_top_camera.py](scripts/so101_windows_top_camera.py) | `--windows-python` 默认值为 `/mnt/d/python/python.exe`，改成 Windows 解释器在 WSL 中的路径。按实际 USB ID 修改 `TOP_CAMERA_VID`、`TOP_CAMERA_PID`，原值为 `32e6:9228` |

### 2.2 校准与只读预检

确认两臂电机 ID 已配置、底座夹紧、活动区清空、现场可立即断电。首次使用按提示分别校准，已有匹配校准时跳过校准命令。下面从已修改的脚本读取端口，设备 ID 与录制入口保持一致。

```bash
LEADER=$(.venv/bin/python -c 'from scripts.so101_v2 import LEADER; print(LEADER)')
FOLLOWER=$(.venv/bin/python -c 'from scripts.so101_v2 import FOLLOWER; print(FOLLOWER)')
.venv/bin/lerobot-calibrate --teleop.type=so101_leader --teleop.id=so101_leader --teleop.port="$LEADER"
.venv/bin/lerobot-calibrate --robot.type=so101_follower --robot.id=so101_follower --robot.port="$FOLLOWER"
```

校准根目录默认在 `~/.cache/huggingface/lerobot/calibration/`，可通过 `HF_LEROBOT_CALIBRATION` 指定。保留其中的 `teleoperators/so_leader/so101_leader.json` 和 `robots/so_follower/so101_follower.json`。跨机器训练时一并迁移对应的从臂文件，保留子目录结构。

```bash
.venv/bin/python scripts/so101_v2_preflight.py
```

检查 `outputs/preview/v2_preflight_*` 的 JSON 和双路图片。确认画面正确、两臂姿态接近、主臂在从臂范围内。若肩肘余量不足 3°，先调整起点再复查。相机超时时先查 Windows 解释器、相机占用和 WSL 设备是否掉线。桥接占用本机 5555，录制预览使用 9876 和 9090。

### 2.3 每批采集 5 条

**以下命令会驱动从臂。** 固定相机、玩偶起点和白盒位置，操作员就位后再运行。预检通过后直接进入遥操作。`STOP_ACT` 仅供部分自主部署脚本检查，无法阻止遥操作，也不能代替硬件急停。

```bash
.venv/bin/python scripts/so101_v2.py record --count 5
.venv/bin/python scripts/so101_v2.py check
```

打开终端打印的 Rerun 地址查看画面，按键时保持终端焦点。完成抓起、搬运、入盒、松爪和撤离后按 `n`，按提示复位场景再按 `n`。失败按 `r` 重录，按 `q` 退出后复核末条。复位超时也可能已保存确认过的示范，重启前先检查条数。

首次录制创建 `outputs/so101/pick_place_v2/`，以后 `--count` 表示新增条数。`check` 核对任务、时间戳、关节范围和视频元数据，并输出条数、帧数与起点统计。逐条回看 `videos/` 下的两路视频确认入盒。按原实验规模共录 4 批，累计 20 条。自采帧数随动作时长变化。

<a id="train"></a>
## 3. 训练与离线评估

训练无需连接机械臂。先确认 TorchCodec 可以加载 FFmpeg、CUDA 可用，并联网缓存 ACT 默认的 ResNet-18 权重。

```bash
.venv/bin/python - <<'PY'
import torch
from torchcodec.decoders import VideoDecoder
from torchvision.models import ResNet18_Weights, resnet18
assert torch.cuda.is_available(), "请检查 GPU 驱动和 PyTorch CUDA 构建"
print(torch.__version__, torch.cuda.get_device_name(0))
resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
PY
.venv/bin/python scripts/so101_v2.py check
.venv/bin/python scripts/so101_v2.py train --steps 5000
```

本机历史环境为 Python 3.12.16、PyTorch 2.14.1+cu126、torchvision 0.29.1+cu126、TorchCodec 0.17.0+cpu。上游锁文件解析为 PyTorch 2.15.0、torchvision 0.29.2。若驱动不兼容，需按本机 CUDA 环境匹配这组依赖。

- 至少 5 条且总数为 5 的倍数。每 5 条留最后 1 条验证。20 条时验证编号为 4、9、14、19，从 0 开始计数。归一化统计仅使用其余 16 条。
- 训练自动创建 `outputs/so101/pick_place_v2_relative_20_5000/` 副本。批大小为 4，每 1250 步验证，每 2500 步保存。相同名称的副本或训练目录已存在时会退出，避免覆盖。
- 下面的离线评估固定读取上述 4 条验证示范，适用于 20 条实验。只录了 5 条时可以试训，需补齐数据并重新训练后再按下例评估。

```bash
RUN="$PWD/outputs/train/so101_act_v2_20_5000"
HF_HUB_OFFLINE=1 .venv/bin/python scripts/so101_compare_v2_policies.py \
  --checkpoint "$RUN/checkpoints/005000/pretrained_model" \
  --output "$RUN/eval_5000.json"
```

打开报告中的 `checkpoints`，对比每帧重新预测（`1`）和每 100 帧换动作块（`100`）的 `arm_mae_deg`（五轴平均绝对误差，单位为度）、`grip_mae`（夹爪开度点数）和 `outside_calibration`（超出校准范围的预测）。回放使用已录制的观测，无法验证机械臂走偏后能否自行纠正。

作为读数示例，原实验 5000 步模型在 4 条留出示范（1376 帧）上的逐帧五轴平均绝对误差为 2.47°，每 100 帧换块时为 9.78°。这是使用本地历史数据和权重复测的结果，自采数据不应以此作为通过门槛。

原实验从 5000 步续训至 7500 步。若需要复现这段训练，保留原目录和优化器状态，指定总步数。直接给 V2 脚本传 `--steps 7500` 会从头训练。

```bash
RUN="$PWD/outputs/train/so101_act_v2_20_5000"
HF_HUB_OFFLINE=1 .venv/bin/lerobot-train \
  --config_path="$RUN/checkpoints/005000/pretrained_model/train_config.json" \
  --resume=true --steps=7500 --save_freq=1250
```

## 延伸阅读

- [遥操作指令](doc/SO101_遥操作指令.txt)与 [ACT 训练指令](doc/SO101_ACT训练指令.txt)开头是 V2，后半部分包含第一轮历史命令。请替换作者机器上的路径和设备编号。
- [ACT 动作表示对比](doc/SO101_ACT动作表示对比.md)记录第一轮绝对动作与相对动作实验。
- [干预数据采集指令](doc/SO101_干预数据采集指令.txt)涉及 SmolVLA 真机执行，另需模型、依赖和现场配置。本文复现流程到离线评估为止。
