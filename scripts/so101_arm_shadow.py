"""Read-only multi-axis start assessment. Never write to the bus."""
import argparse
import json
import time
from contextlib import ExitStack
from datetime import datetime

import numpy as np

from so101_act_preview import ROOT,check_devices,make_bus,positions,check_passive
from so101_short_loop import direction_reader
from so101_passive_snapshot import snapshot


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--dynamic", action="store_true")
    parser.add_argument("--full-chunk", action="store_true")
    args=parser.parse_args()
    check_devices()
    with ExitStack() as stack:
        bus=make_bus()
        read=stack.enter_context(positions(bus))
        report=dict(before=snapshot(bus),frames=[])
        submit=direction_reader(stack,shadow=True,full_chunk=args.full_chunk)
        for _ in range(5):
            submit(read()).result(timeout=3)
        start=time.perf_counter()
        print("READY", flush=True)
        while (time.perf_counter()-start<60 if args.dynamic else len(report["frames"])<160):
            check_passive(bus)
            state=read()
            t=time.perf_counter()
            stamp,offsets=submit(state).result(timeout=.3)
            end=time.perf_counter()
            report["frames"].append(dict(state=state.tolist(),seconds=t-start,
                                         chunk=offsets[:31],offsets=[offsets[k][:5] for k in (0,20,25,30)],
                                         age=end-stamp,elapsed=end-t))
            if args.full_chunk:
                report["frames"][-1]["full_chunk"]=offsets
        report["after"]=snapshot(bus)
    path=ROOT/"outputs/preview"/datetime.now().strftime("arm_shadow_%Y%m%d_%H%M%S.json")
    path.write_text(json.dumps(report,allow_nan=False)+"\n")
    x=np.array([r["offsets"] for r in report["frames"]])
    print(path,flush=True)
    print(np.round(np.percentile(x,[0,50,100],axis=0),2))


if __name__=="__main__":
    main()
