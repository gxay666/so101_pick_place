"""Pure checks for one short, decreasing-angle elbow test. No bus access."""
import numpy as np


def verify_direction(states, deltas, times):
    states = np.asarray(states,float)
    deltas = np.asarray(deltas,float)
    times = np.asarray(times,float)
    if (times.ndim!=1 or len(times)<5 or states.shape!=(len(times),6)
            or deltas.shape!=(len(times),3) or not np.isfinite(times).all()
            or not np.isfinite(states).all() or not np.isfinite(deltas).all()):
        raise ValueError("Invalid start evidence")
    dt = np.diff(times)
    if (dt<=0).any() or (dt>2/30).any() or np.ptp(states,axis=0).max()>.1:
        raise ValueError("Uneven timing or changing pose")
    if (deltas>=0).any():
        raise ValueError("Conflicting direction")


def next_goal(initial,previous,position):
    # One tick is 360/4095 degree. All limits rounded down.
    if not all(type(x) is int for x in (initial,previous,position)):
        raise ValueError("Raw integer positions required")
    if not (3027<=initial<=3029 and initial-56<=previous<=initial):
        raise ValueError("Unexpected anchor")
    if not previous-2<=position<=initial+1 or abs(position-previous)>45:
        raise ValueError("Unexpected displacement")
    if initial-position>=11:
        return None
    candidate = max(previous-5,initial-56,position-45)
    if candidate>=previous:
        return None
    return candidate
