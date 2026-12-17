"""Causal read-only target preview. No motor I/O."""
import numpy as np

from so101_calibrated_range import AXES, margins


class Smoother:
    def __init__(self, calibration, bounds, change, alpha, momentum, weight):
        self.calibration = calibration
        self.low, self.high, self.offset, self.step = map(np.asarray, bounds)
        self.change = np.asarray(change)
        self.alpha, self.momentum, self.weight = alpha, momentum, weight
        self.prev = None
        self.last_state = None
        self.velocity = np.zeros(6)
        self.failed = False

    def update(self, raw, state, dt):
        if self.failed:
            raise ValueError("Preview stopped")
        self.failed = True
        raw, state = np.asarray(raw, float), np.asarray(state, float)
        if raw.shape != (6,) or state.shape != (6,) or not np.isfinite(raw).all():
            raise ValueError("Invalid prediction or observation")
        if (margins(state, self.calibration) < 0).any():
            raise ValueError("Observation outside calibration")
        if not 0 < dt <= 2/30:
            raise ValueError("Invalid frame interval")
        h = min(1., dt*30)
        prev = state if self.prev is None else self.prev
        v = self.velocity
        dv = self.change*h
        left = np.maximum.reduce([self.low, state-self.offset, prev+h*np.maximum(-self.step, v-dv)])
        right = np.minimum.reduce([self.high, state+self.offset, prev+h*np.minimum(self.step, v+dv)])
        if (left > right).any():
            raise ValueError("Empty intersection: " + ",".join(AXES[i] for i in np.flatnonzero(left>right)))
        desired = np.clip(state+np.clip(self.weight*(raw-state), -self.offset, self.offset), self.low, self.high)
        drift = 0 if self.last_state is None else state-self.last_state
        target = prev+h*(self.alpha*(desired-prev)+self.momentum*v)+(1-self.alpha-self.momentum)*drift
        self.last_state = state.copy()
        out = np.clip(target, left, right)
        self.velocity = (out-prev)/h
        self.prev = out.copy()
        self.failed = False
        return out


def make_smoother(calibration, report, ratio=.75):
    bounds = report["bounds"]
    if tuple(report["axes"]) != AXES or report["checkpoint"] != 11250:
        raise ValueError("Unexpected model or axes")
    if not np.array_equal(calibration, [bounds["low"], bounds["high"]]):
        raise ValueError("Calibration changed since offline replay")
    low, high, offset, step = map(lambda x: np.asarray(x, dtype=float),
                                  (report["strict_low"], report["strict_high"], bounds["offset"], bounds["step"]))
    if (any(x.shape != (6,) for x in (low, high, offset, step))
            or not np.isfinite([low, high, offset, step, step*ratio]).all()
            or (low < calibration[0]).any() or (high > calibration[1]).any()
            or (low >= high).any() or (offset <= 0).any() or (step <= 0).any() or not 0 < ratio <= 1):
        raise ValueError("Invalid replay limits")
    return Smoother(calibration, (low, high, offset, step), step*ratio, .35, .15, 1.)
