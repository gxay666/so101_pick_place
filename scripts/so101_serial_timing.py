"""Compare passive polling with/without a streaming wrist camera. No writes."""
import json
from datetime import datetime
import time

import numpy as np

from so101_act_preview import (ROOT, WRIST, check_devices, make_bus, positions, check_passive,
                               OpenCVCamera, OpenCVCameraConfig)
from so101_elbow_probe import read_raw


def measure(bus,seconds):
    out = []
    errors = []
    check_passive(bus)
    start = last = time.perf_counter()
    while time.perf_counter()-start<seconds:
        for key in ("Torque_Enable","Status","Present_Current","Present_Position"):
            try:
                v = read_raw(bus,key)
            except ConnectionError as exc:
                # Only in this passive benchmark. Preserve the failure and re-check all torque.
                errors.append(dict(t=time.perf_counter()-start,register=key,error=str(exc)))
                check_passive(bus)
                if len(errors)>5:
                    raise
                break
            if key in ("Torque_Enable","Status") and any(v):
                raise RuntimeError("Unexpected motor state")
        now = time.perf_counter()
        out.append((now-last)*1000)
        last = now
        time.sleep(.002)
    check_passive(bus)
    print(len(out),np.percentile(out,[50,95,99,100]),sum(x>40 for x in out),flush=True)
    print(errors,flush=True)
    return dict(interval_ms=out,failures=errors)


if __name__=="__main__":
    check_devices()
    bus=make_bus()
    with positions(bus):
        report = dict(serial=measure(bus,12))
        wrist=OpenCVCamera(OpenCVCameraConfig(index_or_path=WRIST,width=640,height=480,fps=30,fourcc="MJPG"))
        wrist.connect()
        try:
            wrist.async_read(timeout_ms=500)
            report["with_wrist"]=measure(bus,12)
            wrist.read_latest(max_age_ms=150)
        finally:
            wrist.disconnect()
        report["serial_repeat"]=measure(bus,12)
    path=ROOT/"outputs/preview"/datetime.now().strftime("serial_timing_%Y%m%d_%H%M%S.json")
    path.write_text(json.dumps(report,allow_nan=False)+"\n")
    print(path)
