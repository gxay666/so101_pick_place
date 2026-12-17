"""Read-only checks for this SO-101's STS3215 degree-mode observations and targets."""
import json

import numpy as np
from lerobot.motors import MotorCalibration
from lerobot.utils.constants import HF_LEROBOT_CALIBRATION

AXES = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
CAL_PATH = HF_LEROBOT_CALIBRATION / "robots/so_follower/so101_follower.json"


def load_calibration():
    return {k: MotorCalibration(**v) for k, v in json.loads(CAL_PATH.read_text()).items()}


def calibrated_range(cal):
    """LeRobot centers degree-mode joints at the midpoint of the recorded endpoints."""
    if set(cal) != set(AXES):
        raise ValueError("从臂校准关节名不匹配")
    spans = []
    for i, name in enumerate(AXES, 1):
        c = cal[name]
        if c.id != i or not 0 <= c.range_min < c.range_max <= 4095:
            raise ValueError(f"从臂校准 ID 或行程无效：{name}")
        spans.append(c.range_max - c.range_min)
    half = np.asarray(spans[:5]) * 180.0 / 4095
    return np.r_[-half, 0.0], np.r_[half, 100.0]


def margins(values, bounds):
    """Distance to the nearer endpoint. Negative indicates an out-of-range value."""
    x = np.asarray(values, dtype=float)
    if x.shape[-1:] != (6,) or not np.isfinite(x).all():
        raise ValueError("需要六维有限值")
    low, high = bounds
    return np.minimum(x - low, high - x)


def range_report(values, bounds):
    distances = margins(values, bounds)
    bad = distances < 0
    return {
        "per_axis": dict(zip(AXES, bad.sum(axis=0).tolist())),
        "any_joint": int(bad[:, :5].any(axis=1).sum()),
        "any_channel": int(bad.any(axis=1).sum()),
        "max_excess": dict(zip(AXES, np.maximum(-distances.min(axis=0), 0).tolist())),
    }
