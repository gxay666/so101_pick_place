"""Audit raw demonstrations and validation predictions without hardware."""
import json
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
from torchcodec.decoders import VideoDecoder

ROOT = Path(__file__).resolve().parents[1]/"outputs"
DATA = ROOT/"so101/pick_place_50"
RUN = ROOT/"train/so101_act_50_relative"


def first(mask, start, count=3):
    hits = np.flatnonzero(np.convolve(mask.astype(int), np.ones(count,int), "valid")==count)
    return next((int(i) for i in hits if i>=start), None)


def mark(rgb):
    m = cv2.inRange(cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV),(36,90,20),(85,255,255))
    n, _, stats, centers = cv2.connectedComponentsWithStats(m)
    candidates = [i for i in range(1,n) if 20 < stats[i,3] < 90 and 10 < stats[i,2] < 60
                  and stats[i,4]>240 and 190 < centers[i,0] < 560 and 110 < centers[i,1] < 365]
    if not candidates:
        return None
    j = max(candidates, key=lambda i: stats[i,4])
    return [*centers[j].round(1).tolist(),int(stats[j,3])]


def main():
    eps = pq.read_table(DATA/"meta/episodes").sort_by("episode_index").to_pylist()
    t = pq.read_table(DATA/"data").sort_by("index")
    assert len(eps)==50 and len(t)==15830 and np.array_equal(t["index"],np.arange(len(t)))
    state, actions = (np.array(t[k].to_pylist()) for k in ("observation.state","action"))
    assert np.isfinite([state,actions]).all()
    with np.load(RUN/"corrected_011250.npz") as cache, np.load(RUN/"predictions_011250.npz") as pred:
        assert np.allclose(state,cache["state"]) and np.allclose(actions,cache["truth"])
        raw = cache["raw"].copy()
        raw[pred["indices"]] = pred["chunks"][:,0]
    val = json.loads((RUN/"correction_011250.json").read_text())["validation_ids"]
    report = []
    videos = {}
    panels=[]
    for i, ep in enumerate(eps):
        a,b = ep["dataset_from_index"],ep["dataset_to_index"]
        s,u = state[a:b],actions[a:b]
        assert i==ep["episode_index"] and b-a==ep["length"]
        assert (np.asarray(t["episode_index"])[a:b]==i).all()
        assert np.array_equal(np.asarray(t["frame_index"])[a:b],np.arange(b-a))
        assert np.allclose(np.asarray(t["timestamp"])[a:b],np.arange(b-a)/30,atol=.001)
        g=s[:,5]
        opened=first(g>25,0)
        close=first(g<20,opened)
        stable=first((g>12)&(g<19),close,10)
        release=first(g>np.median(g[stable:stable+10])+4,stable+10)
        start_cmd=first(u[:,5]<12,opened)
        predicted=first(raw[a:b,5]<12,opened)
        row=dict(episode=i,validation=i in val,length=len(s),opened=opened,close=close,stable=stable,
                 release=release,hold_frames=release-stable,pan_change=float(s[release,0]-s[stable,0]),
                 measured=s[stable].tolist(),grip_median=float(np.median(g[stable:release])),
                 command_median=float(np.median(u[stable:release,5])),start_cmd=start_cmd,
                 predicted=predicted,delay=None if predicted is None else predicted-start_cmd,
                 grip_mae=float(abs(raw[a+close-15:a+close+10,5]-u[close-15:close+10,5]).mean()))
        for name, frames in (("top",[len(s)-1]),("wrist",[close-5,stable+4])):
            k="videos/observation.images."+name
            file=DATA/k/f"chunk-{ep[k+'/chunk_index']:03d}/file-{ep[k+'/file_index']:03d}.mp4"
            if name not in videos or videos[name][0]!=file:
                videos[name]=file,VideoDecoder(str(file),num_ffmpeg_threads=3)
            decoder=videos[name][1]
            start=round(ep[k+"/from_timestamp"]*30)
            assert round(ep[k+"/to_timestamp"]*30)-start==len(s) and start+len(s)<=len(decoder)
            images=[decoder[start+j].permute(1,2,0).numpy() for j in frames]
            if name=="top":
                panels.append(cv2.resize(images[0][:,:,::-1],(224,168)))
            else:
                row["pre_mark"],row["held_mark"]=map(mark,images)
        report.append(row)
    (RUN/"grasp_audit.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    cv2.imwrite(str(RUN/"grasp_endpoints.jpg"), np.vstack([np.hstack(panels[j:j+5]) for j in range(0,50,5)]))
    for k in ("hold_frames","grip_median","command_median","pan_change","pre_mark","held_mark"):
        data=[r[k] for r in report if r[k] is not None]
        print(k,len(data),np.percentile(data,[0,10,50,90,100],axis=0).round(2))
    print("val",[(r["episode"],r["delay"],round(r["grip_mae"],2)) for r in report if r["validation"]])


if __name__=="__main__":
    main()
