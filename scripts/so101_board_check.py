"""Offline and live check of the camera PCB location in the fixed overhead view."""
import json
from pathlib import Path
import sys

import cv2

REFERENCE = Path(__file__).resolve().parents[1]/"outputs/preview/deploy_20261213_205822_458690_270_top.jpg"


def board_template():
    gray = cv2.imread(str(REFERENCE), cv2.IMREAD_GRAYSCALE)
    if gray is None or gray.shape != (480,640):
        raise ValueError("Missing PCB reference")
    return gray[252:308,189:239].copy()


def descending(sample, phase):
    return (not sample["returning"] and phase in ("open","closing")
            and sample["frame"] >= 105 and sample["state"][1] >= 39)


def locate(gray, template):
    if gray.shape != (480,640):
        raise ValueError("Unexpected overhead image")
    _, score, _, (x,y) = cv2.minMaxLoc(cv2.matchTemplate(
        gray[130:420,:450],template,cv2.TM_CCOEFF_NORMED))
    return [x,y+130,round(score,5)]


def in_view(board):
    x,y,score = board
    return 155 <= x <= 215 and 215 <= y <= 300 and score >= .65


def replay(path):
    rows = json.loads(path.read_text())["samples"]
    checked = []
    for file in path.parent.glob(path.stem+"_*_top.jpg"):
        index = int(file.stem.split("_")[-2])
        if not index or index > len(rows):
            continue
        sample = rows[index-1]
        if descending(sample,sample.get("phase")):
            board = locate(cv2.imread(str(file),0), board_template())
            checked.append((index, board, in_view(board)))
    return dict(trial=path.name, frames=sorted(checked))


if __name__ == "__main__":
    for name in sys.argv[1:]:
        print(json.dumps(replay(Path(name))))
