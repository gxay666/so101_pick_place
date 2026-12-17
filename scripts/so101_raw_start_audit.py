import pyarrow.parquet as pq,numpy as np,cv2
from torchcodec.decoders import VideoDecoder
from pathlib import Path
base=Path('outputs/so101/pick_place_50')
print(pq.read_table(base/'meta/tasks.parquet').to_pylist(),flush=True)
eps=pq.read_table(base/'meta/episodes').sort_by('episode_index').to_pylist()
data=pq.read_table(base/'data').sort_by('index')
q=np.array(data['observation.state'].to_pylist())[[r['dataset_from_index'] for r in eps]]
print(np.percentile(q,[0,50,100],axis=0))
ims={}
for cam in ['top','wrist']:
 k='videos/observation.images.'+cam
 frames=[];prev=None
 for r in eps:
  p=base/k/f"chunk-{r[k+'/chunk_index']:03d}/file-{r[k+'/file_index']:03d}.mp4"
  if prev!=p:
   dec=VideoDecoder(str(p),num_ffmpeg_threads=2);prev=p
  frames.append(dec[round(r[k+'/from_timestamp']*30)].permute(1,2,0).numpy()[:,:,::-1])
 ims[cam]=np.stack(frames)
import json,torch
from so101_act_preview import ACTPolicy,prepare,make_pre_post_processors
from so101_calibrated_range import calibrated_range,load_calibration
root=Path('outputs/preview')
snapshot=root/'preflight_20261213_214038'
raw=json.loads(snapshot.with_suffix('.json').read_text())
assert not any(raw['state_span']) and raw['before']['raw']['Present_Position']==raw['after']['raw']['Present_Position']
cal=load_calibration()
low,high=calibrated_range(cal)
from so101_calibrated_range import AXES
pos=np.array(raw['after']['raw']['Present_Position'])
cur=low+(high-low)*(pos-[cal[k].range_min for k in AXES])/[cal[k].range_max-cal[k].range_min for k in AXES]
live={k:cv2.imread(f'{snapshot}_{k}.png') for k in ims}
model=Path('outputs/train/so101_act_50_relative/checkpoints/011250/pretrained_model')
torch.set_num_threads(4)
policy=ACTPolicy.from_pretrained(model,local_files_only=True,strict=True).eval()
pre,post=make_pre_post_processors(policy.config,pretrained_path=model)
@torch.inference_mode()
def predict(images,state):
    rgb={k:cv2.cvtColor(v,cv2.COLOR_BGR2RGB) for k,v in images.items()}
    y=post(policy.predict_action_chunk(pre(prepare(rgb,state.astype(np.float32))))).cpu().numpy()[0]
    assert y.shape==(100,6) and np.isfinite(y).all()
    return dict(first=y[0].tolist(),violations=[k for k,v in zip(AXES,(y[0]<low)|(y[0]>high)) if v])
def locate(im,rect,roi):
    x,y,w,h=rect
    a,b,c,d=roi
    ref=live['top'][y:y+h,x:x+w]
    _,score,_,(u,v)=cv2.minMaxLoc(cv2.matchTemplate(im[b:d,a:c],ref,cv2.TM_CCOEFF_NORMED))
    return [x-u-a,y-v-b,round(score,4)]
rows=[]
for i,state in enumerate(q):
    images={k:v[i] for k,v in ims.items()}
    rows.append(dict(episode=i,state=state.tolist(),validation=i%5==4,
                     toy=locate(images['top'],(181,156,80,94),(0,85,385,395)),
                     box=locate(images['top'],(115,3,197,133),(0,0,420,225)),
                     **predict(images,state)))
report=dict(source=snapshot.name,low=low.tolist(),high=high.tolist(),current=cur.tolist(),actual=predict(live,cur),rows=rows)
print(report['actual'],cur,low,high)
for val in [False,True]:
    sub=[r for r in rows if r['validation']==val]
    print(val,len(sub),sum(bool(r['violations']) for r in sub))
    for k in ('toy','box'):
        print(k,np.percentile([r[k] for r in sub],[0,10,50,90,100],axis=0))
(root/'raw_start_214038.json').write_text(json.dumps(report,indent=2,allow_nan=False))
