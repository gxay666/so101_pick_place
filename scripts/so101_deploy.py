"""Single supervised ACT trial. Default mode runs all planning without writes."""
import argparse
from contextlib import ExitStack
from datetime import datetime
import json
import signal
import time

import cv2
import numpy as np

from so101_act_preview import ROOT, check_devices, make_bus, positions, check_passive
from so101_calibrated_range import AXES
from so101_elbow_probe import read_raw
from so101_passive_snapshot import snapshot
from so101_rolling import Rolling, BOUNDS, OFFSET
from so101_short_loop import direction_reader
from so101_grasp_audit import mark
from so101_board_check import board_template, descending, locate, in_view

CLOCK = time.perf_counter
SCALE = np.array([360/4095]*5 + [100/1429])
HOME = np.array([2073,830,3028,2745,2028,1775])
PROFILES = {
    # virtual endpoint, speed, per-axis travel in encoder counts, slew per cycle
    "probe": (39, .35, [12, 14, 52, 22, 8, 0], [2, 2, 5, 2, 1, 0]),
    "handoff": (58, .40, [65, 270, 410, 140, 55, 0], [4, 11, 13, 6, 3, 0]),
    "extend": (68, .45, [95, 900, 1000, 300, 120, 100], [5, 20, 22, 11, 6, 18]),
    "align": (148, .52, [180, 1640, 1540, 470, 170, 700], [6, 26, 29, 14, 7, 35]),
    "hover": (97, .52, [160, 1510, 1540, 470, 170, 700], [6, 26, 29, 14, 7, 35]),
    "task": (225, .52, [305, 1640, 1580, 470, 175, 700], [6, 26, 29, 14, 7, 35]),
    "approach": (97, .48, [160, 1400, 1540, 470, 170, 700], [6, 26, 29, 14, 7, 35]),
    "reach": (81, .48, [125, 1250, 1330, 440, 145, 640], [6, 26, 29, 14, 7, 35]),
}
STOP = ROOT/"outputs/preview/STOP_ACT"


def shutdown(bus):
    try:
        bus.sync_write("Torque_Enable", dict.fromkeys(AXES, 0), normalize=False, num_retry=2)
        check_passive(bus)
    except Exception:
        for name in AXES:
            try:
                bus.write("Torque_Enable", name, 0, normalize=False, num_retry=2)
            except Exception:
                continue
        check_passive(bus)


def guard():
    if STOP.exists():
        raise RuntimeError("STOP_ACT")


def state_of(pos, lower, upper):
    if pos.shape != (6,) or not np.isfinite(pos).all() or (pos < lower).any() or (pos > upper).any():
        raise ValueError("Encoder outside calibration")
    return BOUNDS[0] + (pos-lower)*SCALE


def contact_limit(desired, actual, previous, current):
    """Use raw ticks. Reduce the demand when contact current rises."""
    if desired >= actual:
        return desired
    gap = 74 if current < 65 else 54
    rate = 10 if actual < 2100 or current >= 20 else 25
    return max(desired, actual-gap, previous-rate)


def bounded(desired, prev, pos, lo, hi, slew):
    if not np.isfinite(desired).all() or (abs(prev-pos)*SCALE > OFFSET).any():
        raise ValueError("Tracking conflict")
    lag = np.floor(OFFSET*.65/SCALE).astype(int)
    left = np.maximum.reduce([lo, prev-slew, pos-lag])
    right = np.minimum.reduce([hi, prev+slew, pos+lag])
    if (left > right).any():
        raise ValueError("Empty command intersection")
    return np.clip(np.rint(desired).astype(int), left, right)


HOVER = ROOT/"outputs/preview/deploy_20261213_203524_109728_181_wrist.jpg"
REFERENCE = ROOT/"outputs/preview/scene_20261213_203930_top.jpg"


def scene_difference(rgb, reference):
    changed = np.mean(abs(rgb.astype(np.int16)-reference), axis=2) > 40
    return float(changed[:, :340].mean()), float(changed.mean())


def check_scene(rgb, reference):
    left, full = scene_difference(rgb, reference)
    if left > .045 or full > .14:
        raise ValueError("Scene differs from the reviewed setup")
    return full


class WristGuide:
    """Local image correction for the green feature on this particular toy."""
    def __init__(self):
        self.pan = -1.5
        self.wrist = 79.
        self.stable = 0
        self.history = []

    def refine(self, point):
        if point is None:
            self.stable = 0
            self.history.clear()
            return False
        self.history.append(point)
        self.history = self.history[-4:]
        if len(self.history) < 4:
            return False
        x,y,h = np.median(self.history,0)
        if not (315 < x < 515 and 155 < y < 340 and 40 <= h <= 77):
            self.stable = 0
            return False
        if abs(y-245)>12:
            self.pan = np.clip(self.pan+np.clip((y-245)/100,-.25,.25),-5,2.5)
        if abs(x-415)>15:
            self.wrist = np.clip(self.wrist+np.clip((415-x)/90,-.3,.3),74,84)
        good = (390 <= x <= 445 and 220 <= y <= 270 and 52 <= h <= 70
                and np.ptp(self.history,0).max() <= 9)
        self.stable = self.stable+1 if good else 0
        return self.stable >= 5


class Task:
    """Supervise ACT with joint feedback. Phase labels do not certify a grasp."""
    def __init__(self, hover=False, align_only=False):
        self.align_only = align_only
        self.hover = hover
        self.phase = "approach"
        self.narrow = 0
        self.previous_grip = None
        self.guide = WristGuide()
        self.commit = False
        self.started = None
        self.release = None
        self.align = None
        self.midpoint = []
        self.resume = None

    def update(self, state, target, frame, point=None):
        pan, lift, elbow, wrist, roll, grip = state
        request_down = target[1] > lift+1
        if self.phase == "approach" and grip >= 27:
            self.phase = "open"
        if self.phase in ("approach", "open") and frame >= 61:
            if self.phase == "approach" and (lift < -55 or elbow > 60):
                self.phase = "launch_lag"
                return True
            # Open before descent. Stay close to demo 17 for this table layout.
            if self.phase == "approach":
                target[1] = min(22, target[1])
            if frame >= 63:
                target[0] = np.clip(target[0], -10, -9)
                target[1] = min(target[1], 36)
            if frame >= 72:
                target[1:5] = np.clip(target[1:5], [34,-32,93,-2], [36,-30,96,2])
            if self.hover:
                target[5] = 39
                return False
            if self.phase == "open" and lift >= 32 and frame >= 88 and request_down:
                self.align = frame if self.align is None else self.align
            target[5] = 39
            if self.align is not None:
                # Finish yaw and wrist rotation above the object before lowering.
                elapsed = frame-self.align
                d = np.clip((elapsed-15)/11, 0., .40)
                if elapsed >= 22 and self.resume is None:
                    if point is None:
                        self.midpoint.clear()
                    else:
                        self.midpoint = (self.midpoint+[point])[-4:]
                    if len(self.midpoint)==4 and np.ptp(self.midpoint,0).max() <= 8:
                        x,y,h = np.median(self.midpoint,0)
                        if 275 <= x <= 410 and 165 <= y <= 285 and 31 <= h <= 49:
                            self.guide.pan += np.clip((y-227)/15,-2,2)
                            self.guide.wrist += np.clip((340-x)/13,-2,2)
                            self.resume = frame+5
                    if self.resume is None and elapsed > 32:
                        self.phase = "midpoint_stop"
                        return True
                if self.resume is not None:
                    d = np.clip(.40+(frame-self.resume)/11,.40,1.)
                if self.resume is not None and frame-self.resume >= 11 and not self.commit:
                    self.commit = self.guide.refine(point) and not self.align_only
                target[:5] = [self.guide.pan,35+11.3*d,-30+10.2*d,self.guide.wrist,0]
                if self.commit:
                    target[5] = 9.5
        if self.phase == "open" and self.commit and grip < 21 and target[5] < 16:
            self.phase = "closing"
            self.started = frame
        if self.phase == "closing":
            stable = self.previous_grip is not None and abs(grip-self.previous_grip) <= .45
            self.narrow = self.narrow+1 if 12 < grip < 19 and stable else 0
            self.previous_grip = grip
            if self.narrow >= 7:
                self.phase = "carry_candidate"
                self.lifted = False
                self.carry_start = frame
            elif grip < 11.5 or frame-self.started > 15:
                self.phase = "miss"
        if self.phase == "closing":
            target[:5] = state[:5]
            target[5] = 9.5
        if self.phase == "carry_candidate":
            if grip < 11.5:
                self.phase = "lost"
            elif lift <= 27 and elbow <= -27:
                self.lifted = True
            target[5] = 9.5
            target[1:5] = np.clip(target[1:5], [21,-35,94,-3], [24,-30,99,8])
            if not self.lifted:
                target[0] = self.guide.pan
            else:
                target[0] = np.clip(target[0], min(19,pan+1.4), 20)
                if 18 <= pan <= 21 and lift < 30:
                    self.phase = "over_box_candidate"
                    self.box_start = frame
        if self.phase == "over_box_candidate":
            target[:5] = np.clip(target[:5], [18,35,-32,94,1], [20,37,-29,98,8])
            target[5] = 9.5
            if 17 <= pan <= 22 and lift >= 34 and frame-self.box_start >= 10:
                target[5] = 40
                if grip >= 30:
                    self.phase = "release_candidate"
                    self.release = frame
        if self.phase == "release_candidate":
            target[:5] = np.clip(target[:5], [18,35,-32,94,1], [20,37,-29,98,8])
            target[5] = 40
        if self.phase in ("miss","lost"):
            return True
        if self.phase == "approach" and frame > 110:
            return True
        if self.phase == "open" and frame > 158:
            return True
        return self.release is not None and frame-self.release > 4


def run(bus, submit, record, profile, active):
    end, speed, cap, slew = PROFILES[profile]
    cap, slew = np.array(cap), np.array(slew)
    raw = record["before"]["raw"]
    origin = np.array(raw["Present_Position"])
    if (any(raw["Status"]) or any(raw["Operating_Mode"]) or raw["Lock"] != [1]*6
            or (abs(origin-HOME)>[60,30,30,160,120,35]).any()
            or max(raw["Present_Temperature"]) >= 50 or raw["Torque_Limit"][5] > 500):
        raise RuntimeError("Unexpected starting pose or registers")
    lower = np.array([bus.calibration[k].range_min for k in AXES])
    upper = np.array([bus.calibration[k].range_max for k in AXES])
    if upper[-1]-lower[-1] != 1429 or any(bus.calibration[k].drive_mode for k in AXES):
        raise ValueError("Unexpected calibration")
    home = state_of(origin, lower, upper)
    lo = np.maximum(origin-cap, lower+2)
    hi = np.minimum(origin+cap, upper-2)
    lo[1], hi[2] = origin[1], origin[2]
    if (lo > origin).any() or (hi < origin).any():
        raise ValueError("Insufficient starting margin")
    # Restore the known parked pose on long trials to avoid accumulating gear backlash.
    park = origin.copy() if profile in ("probe", "handoff") else HOME.copy()
    if (abs(park-origin) > cap).any():
        raise ValueError("Park outside envelope")
    last = []
    for i in range(12):
        guard()
        check_passive(bus)
        if read_raw(bus,"Present_Position") != origin.tolist():
            raise RuntimeError("Moving start")
        stamp, delta = submit(home.astype(np.float32)).result(timeout=4)
        if i >= 5:
            if not 0 <= CLOCK()-stamp < .12 or np.max(np.array(delta)[[20,25,30],2]) >= 0:
                raise RuntimeError("Stale or inconsistent launch")
            last.append(delta)
    seed = np.median(last, axis=0)
    policy = Rolling()
    policy.update(home, home+seed, 0.)
    record.update(seed=seed.tolist(), origin=origin.tolist(), limits=[lo.tolist(),hi.tolist()])
    record["park"] = park.tolist()
    guard()
    check_passive(bus)
    if read_raw(bus,"Present_Position") != origin.tolist() or CLOCK()-stamp > .14:
        raise RuntimeError("Pose or timing changed")
    goal = origin.copy()
    expected = [1]*6 if active else [0]*6
    task = Task(profile == "hover", profile == "align") if profile in ("task", "hover", "align") else None
    path = []
    hover_checked = False
    fixed_pose = None
    def send(candidate):
        guard()
        if active:
            bus.sync_write("Goal_Position", dict(zip(AXES, candidate.tolist(), strict=True)), normalize=False)
            if read_raw(bus,"Goal_Position") != candidate.tolist():
                raise RuntimeError("Target readback mismatch")

    start = last_time = CLOCK()
    send(origin)
    frame = 0.
    returning = False
    settled = 0
    park_ticks = 0
    while True:
        guard()
        tick = CLOCK()
        pos = np.array(read_raw(bus,"Present_Position"))
        state = state_of(pos, lower, upper)
        torque = read_raw(bus,"Torque_Enable")
        status = read_raw(bus,"Status")
        current = read_raw(bus,"Present_Current")
        sample = dict(t=tick-start, frame=frame, pos=pos.tolist(), state=state.tolist(), goal=goal.tolist(),
                      torque=torque, status=status, current=current, returning=returning)
        record["samples"].append(sample)
        if torque != expected or any(status) or max(current)>120:
            raise RuntimeError(f"Torque={torque}, status={status}, current={current}")
        if (pos < lo-8).any() or (pos > hi+8).any() or (abs(goal-pos)*SCALE > OFFSET).any():
            raise RuntimeError("Pose or tracking outside test")
        if CLOCK()-last_time > .15 or tick-start > 2*end/(20*speed)+5:
            raise TimeoutError("Monitoring timeout")
        if tick-start < .20:
            if (abs(pos-origin)>4).any():
                raise RuntimeError("Hold drift")
            time.sleep(.006)
            last_time = tick
            continue
        if returning:
            if len(path) % 8 == 0:
                stamp = submit.observe()
                sample["return_age"] = CLOCK()-stamp
                if not 0 <= CLOCK()-stamp < .12:
                    raise TimeoutError("Stale return observation")
            if path:
                open_return = task and task.phase != "launch_lag"
                desired = goal.copy() if open_return and state[5] < 30 else path.pop()
                if open_return:
                    # Retract with open jaws, then close only at the parked pose.
                    desired[5] = min(hi[5], lower[5]+500)
            else:
                lo = np.minimum(lo, park)
                hi = np.maximum(hi, park)
                desired = park.copy()
                park_ticks += 1
                if task and park_ticks <= 9 and pos[3] > park[3]+8:
                    desired[3] -= 5
            if not path and park_ticks >= 10 and np.array_equal(goal, park):
                settled += 1
                if settled >= 7:
                    if not active:
                        return "preview_complete"
                    if max(int(origin[2])-s["pos"][2] for s in record["samples"]) < 4:
                        return "departure_unconfirmed"
                    return "returned" if (abs(pos-park)<=[8,8,8,8,8,12]).all() else "return_error"
        else:
            stamp, delta = submit(state.astype(np.float32)).result(timeout=.12)
            age = CLOCK()-stamp
            if not 0 <= age < .12 or CLOCK()-tick > .13:
                raise TimeoutError("Stale observation")
            frame = min(end, frame+speed)
            pred = policy.update(state, state+np.asarray(delta), frame)
            if task:
                if not hover_checked and frame >= 86:
                    hover_checked = True
                    score = record["hover_score"]
                    if score < .65 or not 30 < state[5] < 46:
                        record["visual_stop"] = True
                        returning = True
                if not returning:
                    returning = task.update(state, pred, frame, sample.get("marker"))
                if profile == "task" and task.phase == "open" and pred[5] < 15 and state[5] >= 37 and fixed_pose is None:
                    sample["close_score"] = record.get("close_score", 0)
                    if sample["close_score"] < .65:
                        record["visual_stop"] = True
                        returning = True
                if profile == "task" and task.phase in ("open","closing") and pred[5] < 15:
                    if fixed_pose is None:
                        fixed_pose = goal[:5].copy()
                        record["closing_pose"] = fixed_pose.tolist()
                    pred[:5] = home[:5]+(fixed_pose-origin[:5])*SCALE[:5]
                sample["phase"] = record["phase"] = task.phase
                if state[1] > 0 and (sum(state[1:4]) > 121 or 2*state[1]+state[2] > 77):
                    returning = True
                    record["workspace_stop"] = True
                if returning or frame >= end:
                    pred = state.copy()
            desired = origin+(pred-home)/SCALE
            sample.update(age=age, predicted=pred.tolist(), first=delta[0])
            path.append(goal.copy())
            returning = returning or frame >= end
        rate = slew
        if task and frame >= 86:
            rate = np.minimum(slew, [5, 10, 10, 7, 5, 25])
        if task and task.phase in ("open", "closing") and frame >= 98:
            rate[-1] = 25
        if returning:
            rate = slew
        if task and fixed_pose is not None and not returning:
            desired[5] = contact_limit(desired[5],pos[5],goal[5],current[5])
        candidate = bounded(desired, goal, pos, lo, hi, rate)
        if CLOCK()-last_time > .16:
            raise TimeoutError("Late command")
        send(candidate)
        goal = candidate
        sample["sent" if active else "preview"] = goal.tolist()
        last_time = CLOCK()
        time.sleep(max(0., tick+1/30-CLOCK()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=PROFILES, default="probe")
    parser.add_argument("--execute", action="store_true", help="Send real motor goals for one supervised trial")
    args = parser.parse_args()
    if not args.execute and args.stage != "probe":
        parser.error("Read-only preview uses --stage probe. Other stages require moving observations.")
    guard()
    check_devices()
    def stop(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)
    path = ROOT/"outputs/preview"/datetime.now().strftime("deploy_%Y%m%d_%H%M%S_%f.json")
    rec = dict(stage=args.stage, active=args.execute, samples=[], diagnostics=[])
    print(path, flush=True)
    images = []
    reference = cv2.cvtColor(cv2.imread(str(REFERENCE)), cv2.COLOR_BGR2RGB)
    template = cv2.imread(str(HOVER), cv2.IMREAD_GRAYSCALE)[205:380, 308:435]
    head = cv2.imread(str(ROOT/"outputs/preview/deploy_20261213_205822_458690_270_wrist.jpg"),0)[307:417,375:453]
    close_template = cv2.imread(str(ROOT/"outputs/preview/deploy_20261213_205822_458690_270_wrist.jpg"),0)[245:411,360:446]
    pcb = board_template()
    def capture(frames, timestamps):
        if rec["samples"] and descending(rec["samples"][-1], rec.get("phase")):
            board = locate(cv2.cvtColor(frames["top"], cv2.COLOR_RGB2GRAY), pcb)
            rec["samples"][-1]["board"] = board
            if not in_view(board):
                images.append((len(rec["samples"]), frames))
                rec["board_stop"] = True
                raise RuntimeError("Overhead PCB location inconsistent with descent")
        if rec["samples"] and rec["samples"][-1]["frame"] > 98 and rec.get("phase") == "open":
            rec["samples"][-1]["marker"] = mark(frames["wrist"])
            region = cv2.cvtColor(frames["wrist"][140:480,200:505], cv2.COLOR_RGB2GRAY)
            gray = cv2.cvtColor(frames["wrist"][230:480,210:540],cv2.COLOR_RGB2GRAY)
            _,score,_,(x,y) = cv2.minMaxLoc(cv2.matchTemplate(gray,head,cv2.TM_CCOEFF_NORMED))
            rec["samples"][-1]["head"] = [x+249,y+285,score]
            rec["close_score"] = float(cv2.matchTemplate(region, close_template, cv2.TM_CCOEFF_NORMED).max())
        if rec["samples"] and 82 < rec["samples"][-1]["frame"] < 87:
            region = cv2.cvtColor(frames["wrist"][150:450,245:500], cv2.COLOR_RGB2GRAY)
            rec["hover_score"] = float(cv2.matchTemplate(region, template, cv2.TM_CCOEFF_NORMED).max())
        if not rec["samples"] and args.execute:
            if not images:
                images.append((0,frames))
            rec["scene_change"] = check_scene(frames["top"], reference)
        if len(rec["diagnostics"]) % 8 == 0 or (rec["samples"] and rec["samples"][-1]["returning"]):
            images.append((len(rec["samples"]), frames))
    with path.open("x") as log, ExitStack() as stack:
        try:
            bus = make_bus()
            stack.enter_context(positions(bus))
            check_passive(bus)
            submit = direction_reader(stack, rec["diagnostics"], shadow=True, full_chunk=True, observer=capture)
            rec["before"] = snapshot(bus)
            try:
                rec["result"] = run(bus, submit, rec, args.stage, args.execute)
            finally:
                if args.execute:
                    shutdown(bus)
                check_passive(bus)
                rec["all_off"] = True
                time.sleep(.35)
                rec["after"] = snapshot(bus)
        except BaseException as e:
            rec["error"] = repr(e)
            if args.execute and rec["samples"]:
                STOP.touch(exist_ok=True)
            raise
        finally:
            if rec.get("phase") is not None:
                print("phase", rec["phase"], "visual_stop", rec.get("visual_stop", False),
                      "workspace_stop", rec.get("workspace_stop", False), flush=True)
            json.dump(rec, log, allow_nan=False)
            log.flush()
            print(rec.get("result"), rec.get("error"), rec.get("all_off"), len(rec["samples"]), flush=True)
            for index, frames in images:
                for name, rgb in frames.items():
                    cv2.imwrite(str(path.with_suffix(""))+f"_{index}_{name}.jpg", cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))


if __name__ == "__main__":
    main()
