"""Replay recorded inference intervals on a fixed V2 image pair. No hardware access."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torchcodec.decoders import VideoDecoder

from so101_act_preview import prepare
from so101_smolvla_control import Predictor
from so101_v2 import DATA


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path)
    path = parser.parse_args().trial
    log = json.loads(path.read_text())
    rows = list(log["samples"])
    if log.get("error", "").startswith("TimeoutError") and "last_decision" in log:
        rows.append(log["last_decision"])
    torch.set_num_threads(4)
    images = {}
    for name in ("top", "wrist"):
        video = sorted((DATA / "videos" / ("observation.images." + name)).rglob("*.mp4"))[0]
        images[name] = VideoDecoder(str(video), dimension_order="NHWC")[0].numpy()
    model = Predictor()

    def sample(row):
        return prepare(images, np.array(row["state"], dtype=np.float32))

    model(sample(rows[0]), verify=True)
    results = []
    for warm in (False, True, False, True):
        for _ in range(2):
            model(sample(rows[0]))
        timings, outputs, warmups = [], [], []
        start = time.perf_counter()
        for i, row in enumerate(rows):
            timestamp = rows[i - 1]["seconds"] if i else 0
            time.sleep(max(0, start + timestamp - time.perf_counter()))
            if "infer_ms" in row:
                before = time.perf_counter()
                outputs.append(model(sample(row)))
                timings.append([i, round((time.perf_counter() - before) * 1000, 2)])
            elif warm and model.warm_if_idle(row["index"]):
                warmups.append(i)
        if not results:
            reference = np.array(outputs)
        np.testing.assert_allclose(outputs, reference, atol=1e-5)
        print("warm", warm, "last", timings[-1], "max_ms", max(t for _, t in timings), flush=True)
        results.append(dict(warm=warm, timings=timings, warmups=warmups))
    path.with_name("latency_" + path.name).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
