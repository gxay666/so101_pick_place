"""Summarize a trial from disk. No inference of pick success from motor data."""
import json
from pathlib import Path
import sys

import numpy as np


def audit(data):
    rows = data["samples"]
    result = dict(active=data["active"], stage=data["stage"], result=data.get("result"),
                  error=data.get("error"), n=len(rows), phases={})
    after = data.get("after", {}).get("raw", {})
    result["off_verified"] = bool(data.get("all_off") and after.get("Torque_Enable") == [0]*6)
    result["status"] = after.get("Status")
    if not rows:
        return result
    pos = np.array([s["pos"] for s in rows])
    t = np.array([s["t"] for s in rows])
    if not np.isfinite(t).all() or (np.diff(t)<=0).any():
        raise ValueError("Invalid timestamps")
    result.update(seconds=float(t[-1]), max_poll_ms=float(np.diff(t).max(initial=0)*1000),
                  max_age_ms=max((s.get("age",0)*1000 for s in rows), default=None),
                  peak_displacement_ticks=abs(pos-pos[0]).max(0).tolist(),
                  max_tracking_ticks=abs(pos-np.array([s["goal"] for s in rows])).max(0).tolist(),
                  peak_current_raw=np.max([s["current"] for s in rows],axis=0).tolist())
    if "Present_Position" in after:
        result["park_error_ticks"] = (np.array(after["Present_Position"])-data.get("park",pos[0])).tolist()
    for i, s in enumerate(rows):
        if "phase" in s:
            result["phases"].setdefault(s["phase"],i)
    return result


if __name__ == "__main__":
    for name in sys.argv[1:]:
        path = Path(name)
        summary = audit(json.loads(path.read_text()))
        print(path.name, json.dumps(summary, allow_nan=False))
