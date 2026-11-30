"""Check whether measured tracks look like anything the walk model can produce.

Run this before any inference. A posterior is only meaningful if the model could have generated the
tracks. The simulated walker moves at constant speed and turns a little at a time, so successive
steps point the same way and have similar lengths. Localisation noise on a still cell makes
successive steps point in opposite ways, and a link to the wrong cell makes a single long step in
which brightness and size change.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from multitarget_model import simulate_scene
from train_multitarget_model import HIGH, LOW

JUMP_UM = 8.0
STATISTICS = ("step_cosine", "speed_cv", "msd_exponent")


def track_statistics(positions: np.ndarray) -> dict[str, float]:
    """Statistics that do not depend on the unit of length, plus the median step."""
    step = np.diff(positions, axis=0)
    length = np.hypot(step[:, 0], step[:, 1])
    product = np.maximum(length[1:] * length[:-1], 1e-12)

    def squared_displacement(lag: int) -> float:
        return float(np.mean(np.sum((positions[lag:] - positions[:-lag]) ** 2, axis=1)))

    lag = min(8, len(positions) // 2)
    growth = max(squared_displacement(lag), 1e-12) / max(squared_displacement(1), 1e-12)
    return {
        "median_step": float(np.median(length)),
        "step_cosine": float(np.mean(np.sum(step[1:] * step[:-1], axis=1) / product)),
        "speed_cv": float(length.std() / max(length.mean(), 1e-12)),
        "msd_exponent": float(np.log(growth) / np.log(lag)),
    }


def simulated_statistics(count: int = 1000, samples: int = 50, seed: int = 0) -> pd.DataFrame:
    """Statistics of simulated single-target walks with parameters from the prior."""
    times = np.arange(samples, dtype=float)
    rows = []
    for index, theta in enumerate(np.random.default_rng(seed).uniform(LOW, HIGH, (count, 4))):
        path, _ = simulate_scene(
            theta,
            1,
            seed,
            index,
            radius=80.0,
            target_L_mode="physical_length",
            turn_bias_mode="wrapped",
            sequence_length=samples,
        )
        positions = [np.interp(times, path.t, axis) for axis in (path.x, path.y)]
        rows.append(track_statistics(np.column_stack(positions)))
    return pd.DataFrame(rows)


def measured_statistics(data: pd.DataFrame, min_frames: int = 20) -> pd.DataFrame:
    """One row per track, with the share of its path that comes from jumps."""
    rows = []
    for cell_id, track in data.sort_values("frame").groupby("cell_id"):
        if len(track) < min_frames:
            continue
        positions = track[["x", "y"]].to_numpy(float)
        length = np.hypot(*np.diff(positions, axis=0).T)
        logs = np.log(track[["area_px", "mean_intensity"]].to_numpy(float))
        change = np.abs(np.diff(logs, axis=0)).sum(axis=1)
        jump = length > JUMP_UM
        rows.append(
            {
                "cell_id": cell_id,
                "cell_type": track["cell_type"].iloc[0],
                "frames": len(track),
                **track_statistics(positions),
                "jump_share": float(length[jump].sum() / max(length.sum(), 1e-12)),
                "change_in_jumps": float(change[jump].mean()) if jump.any() else np.nan,
                "change_otherwise": float(change[~jump].mean()) if (~jump).any() else np.nan,
            }
        )
    return pd.DataFrame(rows)


def compatible(measured: pd.DataFrame, simulated: pd.DataFrame, tail: float = 0.005) -> pd.Series:
    """True for tracks whose every statistic lies in the central range of the simulated ones."""
    inside = pd.Series(True, index=measured.index)
    for name in STATISTICS:
        low, high = simulated[name].quantile([tail, 1 - tail])
        inside &= measured[name].between(low, high)
    return inside


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="+", help="Cleaned track CSVs")
    parser.add_argument("--cell-type", default="NK")
    parser.add_argument("--min-frames", type=int, default=20)
    args = parser.parse_args()
    data = pd.concat([pd.read_csv(path) for path in args.inputs], keys=range(len(args.inputs)))
    data["cell_id"] = data.index.get_level_values(0).astype(str) + "_" + data["cell_id"]
    tracks = measured_statistics(data[data["cell_type"] == args.cell_type], args.min_frames)
    if tracks.empty:
        parser.error(f"no {args.cell_type} track has at least {args.min_frames} frames")
    simulated = simulated_statistics()
    print(f"{len(tracks)} {args.cell_type} tracks with at least {args.min_frames} frames")
    print(f"{'':14s}{'model 1%..99%':>22s}{'tracks 10%, 50%, 90%':>30s}")
    for name in STATISTICS:
        low, high = simulated[name].quantile([0.01, 0.99])
        spread = "  ".join(f"{value:+.2f}" for value in tracks[name].quantile([0.1, 0.5, 0.9]))
        print(f"{name:14s}{f'{low:+.2f} .. {high:+.2f}':>22s}{spread:>30s}")
    print(f"tracks the model could have produced: {compatible(tracks, simulated).sum()}")
    print(f"median step {tracks['median_step'].median():.2f} um")
    print(
        f"path length from steps above {JUMP_UM:g} um: {tracks['jump_share'].mean():.0%};"
        f" brightness and size change {tracks['change_in_jumps'].median():.2f} across them, "
        f"{tracks['change_otherwise'].median():.2f} otherwise"
    )


if __name__ == "__main__":
    main()
