"""Prepare fixed-window target-centered observations for the experimental model."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def transform_pair(pair: pd.DataFrame, window: int = 50) -> pd.DataFrame:
    pair = pair.sort_values("frame").drop_duplicates("frame").reset_index(drop=True)
    if len(pair) < 2:
        raise ValueError("Each pair needs at least two observations")
    if {"relative_x_um", "relative_y_um"}.issubset(pair):
        rel_x = pair["relative_x_um"]
        rel_y = pair["relative_y_um"]
    elif {"source_target_x", "source_target_y"}.issubset(pair):
        rel_x = pair["x"] - pair["source_target_x"]
        rel_y = pair["y"] - pair["source_target_y"]
    else:
        raise ValueError("Pair data must contain target-relative coordinates")
    angle = float(np.arctan2(rel_y.iloc[0], rel_x.iloc[0]))
    rotation = -np.pi - angle
    c, s = np.cos(rotation), np.sin(rotation)
    x = rel_x.to_numpy(float) * c - rel_y.to_numpy(float) * s
    y = rel_x.to_numpy(float) * s + rel_y.to_numpy(float) * c
    time = pair["time_s"].to_numpy(float)
    normalized = (time - time[0]) / (time[-1] - time[0])
    model_time = np.linspace(0.0, 1.0, window)
    return pd.DataFrame(
        {
            "pair_id": pair["pair_id"].iloc[0],
            "frame_index": np.arange(window),
            "time_norm": model_time,
            "x_relative_um": np.interp(model_time, normalized, x),
            "y_relative_um": np.interp(model_time, normalized, y),
            "initial_distance_um": float(np.hypot(x[0], y[0])),
            "frame_interval_s": float(np.median(np.diff(time))),
            "duration_s": float(time[-1] - time[0]),
        }
    )


def prepare(input_path: Path, output_path: Path, window: int = 50) -> None:
    data = pd.read_csv(input_path)
    required = {"pair_id", "time_s"}
    missing = required - set(data)
    if missing:
        raise ValueError(f"Input is missing columns: {sorted(missing)}")
    result = pd.concat(
        [transform_pair(pair, window) for _, pair in data.groupby("pair_id")],
        ignore_index=True,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("experimental_data/experimental_model_data.csv"),
    )
    parser.add_argument("--window", type=int, default=50)
    args = parser.parse_args()
    prepare(args.input, args.output, args.window)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
