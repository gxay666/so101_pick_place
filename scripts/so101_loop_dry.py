"""Time camera pairing and inference while monitoring a torque-off follower."""
from contextlib import ExitStack
from datetime import datetime
import json
import time

import numpy as np

from so101_act_preview import ROOT,check_devices,make_bus,positions,check_passive
from so101_short_loop import direction_reader,read_raw,gate


def main():
    check_devices()
    stats = []
    samples = []
    with ExitStack() as stack:
        bus = make_bus()
        read = stack.enter_context(positions(bus))
        check_passive(bus)
        submit = direction_reader(stack,stats)
        for _ in range(5):
            submit(read()).result(timeout=3)
        start = time.perf_counter()
        last_diag = start - .10
        while time.perf_counter()-start<25:
            t = time.perf_counter()
            future = submit(read())
            last = t
            gaps = []
            times = []
            while True:
                now_poll = time.perf_counter()
                keys = ("Torque_Enable","Status","Present_Current","Present_Position") if now_poll-last_diag>=.10 else ("Present_Position",)
                if len(keys)>1:
                    last_diag = now_poll
                for key in keys:
                    t0=time.perf_counter()
                    v=read_raw(bus,key)
                    times.append((key,1000*(time.perf_counter()-t0)))
                    if key in ("Status","Torque_Enable") and any(v):
                        raise RuntimeError("Unexpected motor state")
                now = time.perf_counter()
                gaps.append(now-last)
                last = now
                if future.done():
                    break
                time.sleep(.002)

            row = dict(slowest=max(times,key=lambda x:x[1]),elapsed_ms=(now-t)*1000,monitor_ms=max(gaps)*1000)
            try:
                result = future.result()
                row.update(stats[-1])
                row["age_ms"] = (now-result[0])*1000
                gate(result,now)
                if now-t>.20 or max(gaps)>.30:
                    raise RuntimeError("Deadline miss")
            except (TimeoutError,RuntimeError) as exc:
                row["error"] = str(exc)
            samples.append(row)
        check_passive(bus)
    path = ROOT/"outputs/preview"/datetime.now().strftime("loop_dry_%Y%m%d_%H%M%S.json")
    with path.open("x") as f:
        json.dump(samples,f,allow_nan=False)
    print(path,len(samples),sum("error" in s for s in samples))
    for key in ("elapsed_ms","monitor_ms","wait_ms","skew_ms","inference_ms","age_ms"):
        print(key,np.percentile([s[key] for s in samples if key in s],[50,95,99,100]))


if __name__=="__main__":
    main()
