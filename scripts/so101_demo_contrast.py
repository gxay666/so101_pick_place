"""Compare a static ACT chunk to teleoperation targets, never manual shadow actions."""
from pathlib import Path
import json
import sys

import numpy as np
import pyarrow.parquet as pq

from so101_calibrated_range import calibrated_range, load_calibration

OUT = Path(__file__).resolve().parents[1]/"outputs"


def first_three(mask):
    hits = np.flatnonzero(np.convolve(mask.astype(int),np.ones(3,int),"valid")==3)
    return int(hits[0]) if hits.size else None


def main():
    path = Path(sys.argv[1])
    log = json.loads(path.read_text())
    state = np.array([f['state'] for f in log['frames']])
    pred = np.array([f['full_chunk'] for f in log['frames']])
    if pred.shape != (len(state),100,6) or not np.isfinite(pred).all() or np.ptp(state,0).max()>.3:
        raise ValueError('Expected static preview, 100 steps')
    table = pq.read_table(OUT/'so101/pick_place_50/data',columns=['episode_index','frame_index','action','observation.state','timestamp']).sort_by([('episode_index','ascending'),('frame_index','ascending')])
    table = table.filter(np.array(table['frame_index'])<200)
    if not np.array_equal(np.array(table['episode_index']),np.repeat(np.arange(50),200)) or not np.array_equal(np.array(table['frame_index']),np.tile(np.arange(200),50)):
        raise ValueError("Demo alignment")
    if not np.allclose(np.array(table["timestamp"]).reshape(50,200),np.arange(200)/30,atol=.001):
        raise ValueError("Unexpected sample rate")
    obs,action = [np.array(table[k].to_pylist()).reshape(50,200,6) for k in ('observation.state','action')]
    demo = action[:,:100] - obs[:,:1]
    estimates = pred + state[:,None]
    low,high = calibrated_range(load_calibration())
    outside = ((estimates<low)|(estimates>high)).sum(0)
    ids = np.argsort(abs(obs[:,0,:5]-np.median(state,0)[:5]).max(1))[:5]
    result = dict(source=path.name, samples=len(state), state_span=np.ptp(state,0).tolist(), nearest_ids=ids.tolist(),
                  first_outside=outside[0].tolist(), live_state=np.median(state,0).tolist(),
                  live_first=np.median(estimates[:,0],0).tolist(), demo_start=np.median(obs[:,0],0).tolist(),
                  demo_first=np.median(action[:,0],0).tolist(),demo_positive_elbow=int((demo[:,0,2]>0).sum()),
                  after_torque=log['after']['raw']['Torque_Enable'])
    for key,x in [('live',pred),('demos',demo),('nearest',demo[ids]),('demo_actual',obs-obs[:,:1])]:
        result[key] = np.percentile(x,[10,50,90],axis=0).tolist()
    for key,x in [('live',pred),('demos',demo)]:
        result[key+'_events'] = {name:[first_three(m) for m in mask] for name,mask in
            [('elbow_minus_2',x[:,:,2]<=-2),('lift_plus_2',x[:,:,1]>=2),
             ('grip_plus_20',x[:,:,5]>=20)]}
    # Align on the first of three elbow targets at least 2 degrees below start.
    for key,x in [('live',pred),('demos',demo),('demo_actual',obs-obs[:,:1])]:
        starts = result[('demos' if key=='demo_actual' else key)+'_events']['elbow_minus_2']
        indices = [i for i,j in enumerate(starts) if j is not None]
        if key=="demos":
            x = action - obs[:,:1]
        length = min(x.shape[1]-starts[i] for i in indices)
        aligned = np.stack([x[i,starts[i]:starts[i]+length] for i in indices])
        result[key+'_aligned'] = np.percentile(aligned,[10,50,90],axis=0).tolist()
        print(key, length, np.median(aligned[:,::15],0).round(2))
    print({k:v for k,v in result.items() if k not in ('live','demos','nearest','demo_actual') and not k.endswith(('_events','_aligned'))})
    for k in ('live_events','demos_events'):
        for name,indices in result[k].items():
            valid = [i for i in indices if i is not None]
            print(k,name,len(valid),np.percentile(valid,[10,50,90]) if valid else None)
    for j in (0,15,30,45,60,75,90,99):
        print(j,*[np.round(result[k][1][j],2) for k in ('live','demos','nearest')])
    path.with_suffix('.demos.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    template = Path(__file__).with_suffix(".html").read_text()
    path.with_suffix(".demos.html").write_text(template.replace("__DATA__",json.dumps(result,allow_nan=False)))


if __name__ == '__main__':
    main()
