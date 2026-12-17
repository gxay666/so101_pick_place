"""Pixel comparison for this fixed SO-101 tabletop setup only. No Cartesian calibration."""
from pathlib import Path
import json
import argparse

import cv2
import numpy as np


def locate(frame,template):
    if frame is None or frame.shape!=(480,640,3):
        raise ValueError("Expected 640x480 BGR")
    region = frame[135:440,50:335]
    matches = cv2.matchTemplate(region,template,cv2.TM_CCOEFF_NORMED)
    _,score,_,(x,y) = cv2.minMaxLoc(matches)
    h,w = template.shape[:2]
    # The interior of the white tray is the largest bright component above the doll.
    gray = cv2.cvtColor(frame[:190,:335],cv2.COLOR_BGR2GRAY)
    contours,_ = cv2.findContours((gray>222).astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    box = max(contours,key=cv2.contourArea)
    (cx,cy),size,_ = cv2.minAreaRect(box)
    if not 6000<cv2.contourArea(box)<22000 or score<.55:
        raise ValueError(f"Check manually: template={score}, tray area={cv2.contourArea(box)}")
    return dict(toy=[50+x+w/2,135+y+h/2],tray=[cx,cy],score=score)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("frames",type=Path,help="0.png through 49.png and current 50.png")
    parser.add_argument("report",type=Path)
    args=parser.parse_args()
    current=cv2.imread(str(args.frames/"50.png"))
    template=current[178:264,146:226]
    ref=locate(current,template)
    rows=[]
    for i in range(50):
        pos=locate(cv2.imread(str(args.frames/f"{i}.png")),template)
        offset={key:float(np.linalg.norm(np.subtract(pos[key],ref[key]))) for key in ("toy","tray")}
        rows.append(dict(episode=i,**pos,offset_px=offset,combined=float(np.hypot(*offset.values()))))
    rows.sort(key=lambda r:r["combined"])
    print(ref,rows[:3])
    args.report.write_text(json.dumps(dict(live=ref,by_distance=rows),indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
