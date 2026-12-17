"""Read-only STS3215 timing via rustypot on either host. No torque or configuration writes."""
from datetime import datetime
import json
from pathlib import Path
import sys
import time

import rustypot

IDS=list(range(1,7))
PORT="COM6" if sys.platform=="win32" else "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B8E113373-if00"


def read(bus,key):
    result=bus.sync_read_register_with_error(IDS,key,retries=0)
    if len(result)!=6 or any(err for _,err in result):
        raise RuntimeError(f"Servo status: {result}")
    values=[v for v,_ in result]
    if key in ("status","torque_enable") and any(values):
        raise RuntimeError(f"{key}: {values}")
    return values


def main():
    model,definition=rustypot.find_model("sts3215")
    bus=rustypot.Bus(PORT,1_000_000,.05,dict.fromkeys(IDS,definition))
    output=Path(__file__).resolve().parents[1]/"outputs"/"preview"
    path=output/datetime.now().strftime(f"direct_{sys.platform}_%Y%m%d_%H%M%S.json")
    data={"port":PORT,"samples":[],"errors":[]}
    try:
        read(bus,"torque_enable")
        for i in IDS:
            if bus.read_register(i,"model_number")!=model:
                raise RuntimeError("Unexpected device")
        data["initial"]=read(bus,"present_position")
        start=last=time.perf_counter()
        while time.perf_counter()-start<25:
            try:
                for k in ("torque_enable","status","present_current","present_position"):
                    read(bus,k)
            except (OSError,RuntimeError) as exc:
                data["errors"].append([time.perf_counter()-start,k,str(exc)])
                if "timed out" not in str(exc).lower() and "checksum" not in str(exc).lower():
                    raise
                if len(data["errors"])>5:
                    raise
                read(bus,"torque_enable")
            now=time.perf_counter()
            data["samples"].append((now-last)*1000)
            last=now
            time.sleep(.002)
        data["final"]=read(bus,"present_position")
        read(bus,"torque_enable")
    finally:
        bus.close()
        with path.open("x") as f:
            json.dump(data,f,allow_nan=False)
        print(path,flush=True)
    a=sorted(data["samples"])
    print(len(a),[round(a[int((len(a)-1)*p)],2) for p in (.5,.95,.99,1)],sum(v>40 for v in a),data["errors"])


if __name__=="__main__":
    main()
