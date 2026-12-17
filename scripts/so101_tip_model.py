"""Nominal SO101 tip landmarks, millimetres in base coordinates. Not measured clearance.

Source https://github.com/TheRobotStudio/SO-ARM100/tree/main/Simulation/SO101
so101_new_calib.urdf, wrist_roll_follower_so101_v1.stl, moving_jaw_so101_v1.stl.
Tip landmarks use extreme distal vertices, not collision volumes. Zero aperture
is assumed at the calibrated minimum. Check sensitivity to this unknown offset.
"""
import numpy as np

# xyz (mm), rpy (rad). Rounded negligible terms and quarter turns.
H = np.pi / 2
CHAIN = (
    ((38.8353, 0, 62.4), (2*H, 0, -2*H)),
    ((-30.3992, -18.2778, -54.2), (-H, -H, 0)),
    ((-112.57, -28, 0), (0, 0, H)),
    ((-134.9, 5.2, 0), (0, 0, -H)),
    ((0, -61.1, 18.1), (H, .0486795, 2*H)),
    ((20.2, 18.8, -23.4), (H, 0, 0)),
)
FIXED = np.array([-8.9, -.218214, .949706-105.375])
MOVING = np.array([-11.3, -82, 18.9])


def rotation(i, angle):
    a, b = (i+1)%3, (i+2)%3
    mat = np.eye(3)
    mat[a, a] = mat[b, b] = np.cos(angle)
    mat[b, a], mat[a, b] = np.sin(angle), -np.sin(angle)
    return mat


def origins():
    for xyz, (roll, pitch, yaw) in CHAIN:
        yield xyz, rotation(2, yaw) @ rotation(1, pitch) @ rotation(0, roll)


TRANSFORMS = tuple(origins())


def tips(state, jaw_offset=0):
    q = np.array(state, dtype=float, copy=True)
    if q.shape != (6,) or not np.isfinite(q).all() or not 0 <= q[5] <= 100 or not np.isfinite(jaw_offset):
        raise ValueError("Expected five joint angles and calibrated gripper aperture")
    q[5] = q[5] / 100 * 1429 * 360 / 4095 + jaw_offset
    p, r = np.zeros(3), np.eye(3)
    for i, ((xyz, origin), angle) in enumerate(zip(TRANSFORMS, np.deg2rad(q), strict=True)):
        p += r @ xyz
        r = r @ origin @ rotation(2, angle)
        if i == 4:
            fixed = p + r @ FIXED
    return np.stack([fixed, p + r @ MOVING])
