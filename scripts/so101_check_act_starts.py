"""Compare each ACT checkpoint on the ten recorded starting frames only."""
import json

import numpy as np
import pyarrow.parquet as pq
import torch
from torchcodec.decoders import VideoDecoder

from so101_act_replay import RELATIVE_RUN, VAL, run_parser
from so101_calibrated_range import calibrated_range, load_calibration, range_report
from so101_check_act import ACTPolicy, make_pre_post_processors


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    run = run_parser(multiple_steps=False).parse_args().run
    device = "cuda" if torch.cuda.is_available() else "cpu"
    root = run.parents[1] / "so101/pick_place_50_act"
    episodes = pq.read_table(root / "meta/episodes").sort_by("episode_index").to_pylist()
    table = pq.read_table(root / "data").sort_by("index")
    starts = [episodes[i]["dataset_from_index"] for i in VAL]
    samples = table.take(starts)
    assert samples["episode_index"].to_pylist() == VAL and not any(samples["frame_index"].to_pylist())
    batch = {"observation.state": torch.tensor(samples["observation.state"].to_pylist())}
    truth = np.array(samples["action"].to_pylist())
    bounds = calibrated_range(load_calibration())
    for name in ("observation.images.top", "observation.images.wrist"):
        key = "videos/" + name
        frames = []
        for i in VAL:
            ep = episodes[i]
            video = root / key / f"chunk-{ep[key+'/chunk_index']:03d}/file-{ep[key+'/file_index']:03d}.mp4"
            frames.append(VideoDecoder(str(video), num_ffmpeg_threads=2)[round(ep[key + "/from_timestamp"] * 30)])
        batch[name] = torch.stack(frames).to(device).float() / 255
    report = {}
    for folder in sorted((run / "checkpoints").glob("[0-9]*")):
        path = folder / "pretrained_model"
        policy = ACTPolicy.from_pretrained(path, local_files_only=True, strict=True).eval()
        if policy.config.use_relative_actions != (run == RELATIVE_RUN):
            raise ValueError("Checkpoint action representation does not match the run")
        pre, post = make_pre_post_processors(
            policy.config, pretrained_path=path, preprocessor_overrides={"device_processor": {"device": device}}
        )
        pred = post(policy.predict_action_chunk(pre(dict(batch)))[:, 0]).cpu().numpy()
        result = range_report(pred, bounds)
        result["mae"] = np.abs(pred - truth).mean(0).tolist()
        result["shoulder_lift_deg"] = pred[:, 1].tolist()
        print(folder.name, result["any_joint"], result["per_axis"], flush=True)
        report[folder.name] = result
        del policy
    (run / "starts.json").write_text(json.dumps(dict(episodes=VAL, checkpoints=report), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
