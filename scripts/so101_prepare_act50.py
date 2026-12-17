"""Create a separate ACT input dataset with normalization fitted to training episodes only."""
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow.parquet as pq

from lerobot.datasets.compute_stats import aggregate_stats
from lerobot.datasets.io_utils import cast_stats_to_numpy, write_stats
from lerobot.utils.utils import unflatten_dict

ROOT = Path(__file__).resolve().parents[1] / "outputs/so101"
SOURCE = ROOT / "pick_place_50"
DEST = ROOT / "pick_place_50_act"
VAL = list(range(4, 50, 5))


def main():
    if DEST.exists():
        raise SystemExit(f"Already exists: {DEST}. No changes made.")
    episodes = pq.read_table(SOURCE / "meta/episodes").sort_by("episode_index").to_pylist()
    if [ep["episode_index"] for ep in episodes] != list(range(50)):
        raise ValueError("Expected exactly 50 episodes in order")
    train = [ep for ep in episodes if ep["episode_index"] not in VAL]
    stats = aggregate_stats([cast_stats_to_numpy(unflatten_dict(ep)["stats"]) for ep in train])
    table = pq.read_table(SOURCE / "data")
    mask = ~np.isin(table["episode_index"].to_numpy(), VAL)
    for key in ("observation.state", "action"):
        values = np.asarray(table[key].to_pylist())[mask]
        np.testing.assert_allclose(stats[key]["mean"], values.mean(0), atol=1e-5)
        np.testing.assert_allclose(stats[key]["std"], values.std(0), atol=1e-5)
    with TemporaryDirectory(dir=ROOT) as temp:
        staged = Path(temp) / DEST.name
        shutil.copytree(SOURCE, staged)
        write_stats(stats, staged)
        staged.rename(DEST)
    print(f"{DEST}: train {mask.sum()}, val {(~mask).sum()}, validation IDs {VAL}")


if __name__ == "__main__":
    main()
