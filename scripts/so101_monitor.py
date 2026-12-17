"""One STS3215 read per monitoring cycle. No servo writes."""
from so101_calibrated_range import AXES


def read_monitor(bus):
    if any(bus.motors[name].id!=i or bus.motors[name].model!="sts3215"
           for i,name in enumerate(AXES,1)):
        raise ValueError("Unexpected bus layout")
    # STS3215 addresses 40..70 inclusive. Disallow signed or out-of-turn positions.
    rows=bus._connected_bus.sync_read_raw_with_error(list(range(1,7)),40,31)
    if len(rows)!=6 or any(err or len(b)!=31 for b,err in rows):
        raise RuntimeError("Invalid motor packet")
    data=[b for b,_ in rows]
    torque=[b[0] for b in data]
    status=[b[25] for b in data]
    current=[int.from_bytes(b[29:31],"little") for b in data]
    pos=[int.from_bytes(b[16:18],"little") for b in data]
    if any(x>4095 for x in pos) or any(x>1 for x in torque):
        raise RuntimeError("Invalid position or torque")
    return torque,status,current,pos
