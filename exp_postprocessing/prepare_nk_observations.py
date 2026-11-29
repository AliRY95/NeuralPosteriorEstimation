"""Translate selected NK/target pair trajectories to the simulator target."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def _validate_pair_frame(data: pd.DataFrame) -> None:
    required = {"pair_id", "pair_role", "frame", "time_s", "x", "y"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Pair trajectory is missing columns: {sorted(missing)}")
    if set(data["pair_role"]) != {"NK", "target"}:
        raise ValueError("Each pair trajectory must contain exactly one NK and one target")


def transform_pair(
    pair_data: pd.DataFrame,
    *,
    target_x: float = 1.0001,
    target_y: float = 1.0001,
    initial_bearing_rad: float = -np.pi / 4.0,
) -> pd.DataFrame:
    """Return one rotated, translated NK trajectory with target-relative geometry."""
    _validate_pair_frame(pair_data)
    nk = pair_data[pair_data["pair_role"] == "NK"].copy()
    target = pair_data[pair_data["pair_role"] == "target"][["frame", "x", "y"]].copy()
    target = target.rename(columns={"x": "source_target_x", "y": "source_target_y"})
    nk = nk.merge(target, on="frame", how="inner", validate="one_to_one")
    if nk.empty:
        raise ValueError("NK and target have no shared frames")
    nk = nk.sort_values("frame").reset_index(drop=True)

    nk["target_x"] = target_x
    nk["target_y"] = target_y
    nk["relative_x_um"] = nk["x"] - nk["source_target_x"]
    nk["relative_y_um"] = nk["y"] - nk["source_target_y"]
    initial_angle = float(
        np.arctan2(nk["relative_y_um"].iloc[0], nk["relative_x_um"].iloc[0])
    )
    if np.isclose(
        nk["relative_x_um"].iloc[0], 0.0
    ) and np.isclose(nk["relative_y_um"].iloc[0], 0.0):
        raise ValueError("Cannot rotate a trajectory whose initial NK position is the target")
    rotation = initial_bearing_rad - initial_angle
    cosine, sine = np.cos(rotation), np.sin(rotation)
    rotated_x = nk["relative_x_um"] * cosine - nk["relative_y_um"] * sine
    rotated_y = nk["relative_x_um"] * sine + nk["relative_y_um"] * cosine
    nk["relative_x_um"] = rotated_x
    nk["relative_y_um"] = rotated_y
    nk["x_translated"] = target_x + nk["relative_x_um"]
    nk["y_translated"] = target_y + nk["relative_y_um"]
    nk["distance_to_target_um"] = np.hypot(nk["relative_x_um"], nk["relative_y_um"])
    nk["bearing_from_target_rad"] = np.arctan2(
        nk["relative_y_um"], nk["relative_x_um"]
    )
    nk["bearing_to_target_rad"] = np.arctan2(
        -nk["relative_y_um"], -nk["relative_x_um"]
    )

    dt = nk["time_s"].diff().to_numpy(dtype=float)
    dx = nk["x_translated"].diff().to_numpy(dtype=float)
    dy = nk["y_translated"].diff().to_numpy(dtype=float)
    nk["heading_rad"] = np.where(
        (dt > 0) & ((dx != 0) | (dy != 0)),
        np.arctan2(dy, dx),
        np.nan,
    )
    columns = [
        "pair_id",
        "cell_id",
        "cell_type",
        "channel",
        "channel_name",
        "frame",
        "time_s",
        "target_x",
        "target_y",
        "x_translated",
        "y_translated",
        "relative_x_um",
        "relative_y_um",
        "distance_to_target_um",
        "bearing_from_target_rad",
        "bearing_to_target_rad",
        "heading_rad",
    ]
    return nk[columns]


def prepare_pairs(
    pair_directory: Path,
    output_path: Path,
    *,
    target_x: float = 1.0001,
    target_y: float = 1.0001,
    initial_bearing_rad: float = -np.pi / 4.0,
) -> int:
    """Transform every pair CSV in a directory into one NK-only CSV."""
    manifest_path = pair_directory / "pairs.csv"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Pair manifest not found: {manifest_path}")
    manifest = pd.read_csv(manifest_path)
    if "trajectory_file" not in manifest:
        raise ValueError("Pair manifest must contain a trajectory_file column")

    transformed = []
    for trajectory_file in manifest["trajectory_file"]:
        pair_path = pair_directory / str(trajectory_file)
        if not pair_path.exists():
            raise FileNotFoundError(f"Pair trajectory not found: {pair_path}")
        transformed.append(
            transform_pair(
                pd.read_csv(pair_path),
                target_x=target_x,
                target_y=target_y,
                initial_bearing_rad=initial_bearing_rad,
            )
        )
    result = pd.concat(transformed, ignore_index=True) if transformed else pd.DataFrame()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)
    return len(result)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pair_directory", type=Path)
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("experimental_data/nk_observations_fixed_target.csv"),
    )
    parser.add_argument("--target-x", type=float, default=1.0001)
    parser.add_argument("--target-y", type=float, default=1.0001)
    parser.add_argument(
        "--initial-angle-deg",
        type=float,
        default=-45.0,
        help="Target-to-NK bearing for the first frame of each pair (default: -45)",
    )
    args = parser.parse_args()
    rows = prepare_pairs(
        args.pair_directory,
        args.output,
        target_x=args.target_x,
        target_y=args.target_y,
        initial_bearing_rad=np.deg2rad(args.initial_angle_deg),
    )
    print(f"Wrote {rows} NK observations to {args.output}")


if __name__ == "__main__":
    main()
