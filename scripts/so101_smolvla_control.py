"""V2 dual-camera SmolVLA. Run directly for offline replay, without opening devices."""
import json
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "outputs/train/so101_smolvla_v2_20_plus1000/checkpoints/001000/pretrained_model"
TASK = "Pick up the toy and place it in the white box."
# Empirical replan thresholds in degrees and gripper points, not hardware limits.
REPLAN = np.array([10, 19, 21, 10, 10, 21])
HORIZON = 30


class Queue:
    def __init__(self):
        self.index = HORIZON
        self.info = {}
        self.anchor = None

    def next(self, state, predict, observation_time=None, raw_limit=30.0):
        if state.shape != (6,) or not np.isfinite(state).all():
            raise ValueError("Invalid observation")
        self.info = {}
        # In live deployment advance the chunk by wall-clock time (30 Hz action semantics)
        # instead of one index per control tick, so a slower loop does not stretch the trajectory.
        if observation_time is not None and self.index < HORIZON:
            self.index = max(self.index, int(max(0.0, time.perf_counter() - self.anchor) * 30))
        refresh = False
        if self.index < HORIZON:
            gap = self.chunk[self.index] - state
            velocity = state[:5] - self.last_state[:5]
            reversing = (abs(velocity) > 1) & (abs(gap[:5]) > 5) & (gap[:5] * velocity < 0)
            refresh = (abs(gap) > REPLAN).any() or reversing.any()
        self.last_state = state.copy()
        if refresh:
            self.info["discarded"] = self.chunk[self.index].tolist()
            self.index = HORIZON
        if self.index >= HORIZON:
            start = time.perf_counter()
            chunk = predict()
            self.info["infer_ms"] = (time.perf_counter() - start) * 1000
            if chunk.shape != (50, 6) or not np.isfinite(chunk).all():
                raise ValueError("Invalid action chunk")
            self.chunk = chunk
            self.anchor = observation_time if observation_time is not None else time.perf_counter()
            self.index = 0
            if observation_time is not None:
                self.index = min(HORIZON - 1, int(max(0.0, time.perf_counter() - self.anchor) * 30))
        raw = self.chunk[self.index]
        self.info.update(index=self.index, raw=raw.tolist())
        if raw_limit is not None and (
            np.max(abs(raw[:5] - state[:5])) > raw_limit or abs(raw[5]-state[5]) > raw_limit
        ):
            self.index = HORIZON
            raise ValueError("重算后目标与实测仍相差超过 30 度或开度点")
        self.index += 1
        return raw


class _Constants(torch.overrides.TorchFunctionMode):
    """Keep literal attention masks and scale tensors on GPU through capture."""
    def __init__(self):
        super().__init__()
        self.cache = {}

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is torch.tensor and isinstance(args[0], (float, list)):
            key = repr((args, kwargs))
            if key not in self.cache:
                self.cache[key] = func(*args, **kwargs)
            return self.cache[key]
        return func(*args, **kwargs)


class Predictor:
    """Single fixed-shape batch. Copy every input on every graph replay."""
    def __init__(self):
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors
        torch.backends.cuda.matmul.allow_tf32 = True
        self.policy = get_policy_class("smolvla").from_pretrained(
            MODEL, local_files_only=True, strict=True).eval()
        cfg = self.policy.config
        cfg.num_steps = 3
        self.pre, self.post = make_pre_post_processors(cfg, pretrained_path=MODEL)
        self.noise = torch.zeros(1, cfg.chunk_size, cfg.max_action_dim, device="cuda")
        self.graph = None
        self.last_gpu_work = 0.0

    @torch.inference_mode()
    def warm_if_idle(self, index):
        """Called after a successful send. Never enqueue a warmup result as an action."""
        now = time.perf_counter()
        if index >= HORIZON - 2 or now - self.last_gpu_work < 0.120:
            return False
        if self.graph is None or not torch.cuda.current_stream().query():
            return False
        # Same stream as __call__. The action queue owns a separate CPU copy.
        self.graph.replay()
        self.last_gpu_work = now
        return True

    def forward(self, batch):
        return self.policy.predict_action_chunk(dict(batch), noise=self.noise)

    def capture(self, batch):
        self.inputs = {k: v.clone() for k, v in batch.items()}
        vision = self.policy.model.vlm_with_expert.get_vlm_model().vision_model
        emb = vision.embeddings
        # This checkpoint always uses a full rectangular grid, even for padded images.
        saved = {}
        def remember(module, args, kwargs):
            saved["mask"] = kwargs["patch_attention_mask"]
        def positions(module, args, output):
            saved["pos"] = output
        h = emb.register_forward_pre_hook(remember, with_kwargs=True)
        p = emb.position_embedding.register_forward_hook(positions)
        try:
            expected = self.forward(batch)
        finally:
            h.remove()
            p.remove()
        if not saved["mask"].all():
            raise ValueError("Unexpected image patch mask")
        def fixed_grid(pixel_values, patch_attention_mask):
            return emb.patch_embedding(pixel_values).flatten(2).transpose(1, 2) + saved["pos"]
        def fixed_mask(module, args, kwargs):
            return args, dict(kwargs, patch_attention_mask=saved["mask"])
        self.constants = _Constants()
        self.saved = saved
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        handle = vision.register_forward_pre_hook(fixed_mask, with_kwargs=True)
        # The full grid needs no attention mask. Keep SDPA on the same kernel during capture.
        unmask = vision.encoder.register_forward_pre_hook(
            lambda m, args, kw: (args, dict(kw, attention_mask=None)), with_kwargs=True)
        emb.forward = fixed_grid
        try:
            with torch.cuda.stream(stream), self.constants:
                for _ in range(3):
                    self.forward(self.inputs)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    self.output = self.forward(self.inputs)
        finally:
            del emb.forward
            handle.remove()
            unmask.remove()
        torch.cuda.current_stream().wait_stream(stream)
        graph.replay()
        torch.testing.assert_close(self.output, expected, atol=1e-5, rtol=1e-5)
        self.graph = graph

    @torch.inference_mode()
    def __call__(self, sample, verify=False):
        data = self.pre(dict(sample, task=[TASK]))
        batch = {k: v for k, v in data.items() if k.startswith("observation.")}
        if self.graph is None:
            self.capture(batch)
        if batch.keys() != self.inputs.keys():
            raise ValueError("Changed observation keys")
        for k, value in batch.items():
            dest = self.inputs[k]
            if dest.shape != value.shape or dest.dtype != value.dtype:
                raise ValueError(f"Changed input {k}")
            dest.copy_(value)
        self.graph.replay()
        if verify:
            torch.testing.assert_close(self.output, self.forward(batch), atol=1e-5, rtol=1e-5)
        result = self.post(self.output.clone()).cpu().numpy()[0]
        self.last_gpu_work = time.perf_counter()
        return result


def replay():
    import pyarrow.parquet as pq
    from so101_compare_v2_policies import ROOT as data, HOLDOUT, observations
    from so101_calibrated_range import calibrated_range, load_calibration
    from so101_check_bc import limits
    from so101_v2_rollout import checked_target
    torch.set_num_threads(4)
    table = pq.read_table(data / "data").sort_by("index")
    ids = table["episode_index"].to_numpy()
    ii = np.flatnonzero(np.isin(ids, HOLDOUT))
    q, a = [np.array(table[k].to_pylist()) for k in ("observation.state", "action")]
    _, _, offset, step = limits(q, a, ids, HOLDOUT)
    bounds = calibrated_range(load_calibration())
    obs = observations(data, table, ii, HOLDOUT)
    policy = Predictor()
    def infer(i, verify=False):
        return policy({k: v[i:i+1].cuda().float()/255 if v.dtype == torch.uint8 else v[i:i+1]
                       for k, v in obs.items()}, verify=verify)
    infer(0, True)
    results, events, timing = [], [], []
    for episode, close in zip(HOLDOUT, [177, 157, 143, 147], strict=True):
        queue = Queue()
        indices = np.flatnonzero(ids[ii] == episode)
        previous = q[ii[indices[0]]]
        first_stop = None
        raw, final = [], []
        for frame, i in enumerate(indices):
            state = q[ii[i]]
            action = queue.next(state, lambda: infer(i))
            if "infer_ms" in queue.info:
                timing.append(queue.info["infer_ms"])
                events.append(dict(episode=episode, frame=frame, **queue.info))
                np.testing.assert_allclose(infer(i, True), queue.chunk, atol=1e-4)
            raw.append(action)
            if first_stop is None:
                try:
                    target = constrain(action, state, previous, bounds, offset, step)
                    checked_target(target, state, previous, bounds, offset, step)
                    previous = target
                    final.append(previous)
                except ValueError as exc:
                    first_stop = [frame, str(exc)]
        truth = a[ii[indices]]
        def errors(y):
            diff = abs(np.array(y)-truth[:len(y)])
            return dict(arm_mae=float(diff[:, :5].mean()),
                        grip_close_mae=float(diff[close-5:close+6,5].mean()) if len(y)>close+5 else None,
                        max_arm_gap=float(abs(np.array(y)-q[ii[indices[:len(y)]]])[:,:5].max()))
        results.append(dict(episode=episode, frames=len(raw), raw=errors(raw),
                            first_stop=first_stop, constrained_frames=len(final),
                            constrained=errors(final) if final else None))
    report = dict(checkpoint=str(MODEL), results=results, calls=len(events),
                  discards=sum('discarded' in e for e in events),
                  infer_ms_p50_p95_max=np.percentile(timing,[50,95,100]).tolist())
    print(json.dumps(report,indent=2))
    (ROOT/"outputs/preview/smolvla_feedback_20261215.json").write_text(
        json.dumps(dict(report, events=events), indent=2, allow_nan=False))


def constrain(raw, state, previous, bounds, offset, step):
    from so101_check_bc import check_step
    # Use the demonstration-derived target-state lead limit instead of a 5-degree cap.
    return check_step(raw, state, previous, 1/30, (*bounds, offset-1e-6, step-1e-6))


if __name__ == "__main__":
    replay()
