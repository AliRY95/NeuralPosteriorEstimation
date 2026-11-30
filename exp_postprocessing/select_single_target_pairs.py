"""Select one-NK/one-target trajectory pairs from cleaned trajectory CSVs."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class PairCandidate:
    """``shared_frames`` counts frames with both cells. The fractions are taken over every frame in
    which the NK cell sees any target, so a target that is only briefly visible scores low."""

    nk_id: str
    target_id: str
    shared_frames: int
    close_fraction: float
    exclusive_fraction: float
    identity_fraction: float
    median_distance_um: float

    @property
    def score(self) -> tuple[float, float, float, float]:
        return (
            self.exclusive_fraction,
            self.identity_fraction,
            self.close_fraction,
            -self.median_distance_um,
        )


def _candidate_pairs(
    frame_data: pd.DataFrame,
    *,
    radius_um: float,
    min_shared_frames: int,
) -> list[PairCandidate]:
    candidates: list[PairCandidate] = []
    nk_data = frame_data[frame_data["cell_type"] == "NK"]
    target_data = frame_data[frame_data["cell_type"] == "target"]
    target_frames = target_data.groupby("cell_id")["frame"].apply(set).to_dict()

    for nk_id, nk_track in nk_data.groupby("cell_id"):
        distances: list[float] = []
        nearest_ids: list[str] = []
        exclusive: list[bool] = []
        for frame, nk_row in nk_track.groupby("frame", sort=False):
            targets = target_data[target_data["frame"] == frame]
            if targets.empty:
                continue
            coordinates = targets[["x", "y"]].to_numpy(dtype=float)
            distances_to_targets = np.linalg.norm(
                coordinates - nk_row[["x", "y"]].iloc[0].to_numpy(dtype=float),
                axis=1,
            )
            order = np.argsort(distances_to_targets)
            nearest_index = int(order[0])
            second_distance = (
                float(distances_to_targets[order[1]])
                if len(order) > 1
                else float("inf")
            )
            distances.append(float(distances_to_targets[nearest_index]))
            nearest_ids.append(str(targets.iloc[nearest_index]["cell_id"]))
            exclusive.append(
                distances[-1] <= radius_um and second_distance > radius_um
            )

        if len(distances) < min_shared_frames:
            continue
        distances_array = np.array(distances)
        nk_frames = set(nk_track["frame"])
        for target_id in sorted(set(nearest_ids)):
            shared_frames = len(nk_frames & target_frames[target_id])
            if shared_frames < min_shared_frames:
                continue
            target_mask = np.array([candidate == target_id for candidate in nearest_ids])
            candidates.append(
                PairCandidate(
                    nk_id=str(nk_id),
                    target_id=target_id,
                    shared_frames=shared_frames,
                    close_fraction=float(np.mean(distances_array <= radius_um)),
                    exclusive_fraction=float(np.mean(np.array(exclusive) & target_mask)),
                    identity_fraction=float(np.mean(target_mask)),
                    median_distance_um=float(np.median(distances_array[target_mask])),
                )
            )
    return candidates


def find_pairs(
    frame_data: pd.DataFrame,
    *,
    radius_um: float = 20.0,
    min_shared_frames: int = 20,
    min_close_fraction: float = 0.8,
    min_exclusive_fraction: float = 0.8,
    min_identity_fraction: float = 0.8,
) -> list[PairCandidate]:
    """Find globally one-to-one NK/target pairs with stable exclusive proximity."""
    required_columns = {"cell_id", "cell_type", "frame", "x", "y"}
    missing = required_columns - set(frame_data.columns)
    if missing:
        raise ValueError(f"Trajectory CSV is missing columns: {sorted(missing)}")
    if radius_um <= 0 or min_shared_frames < 1:
        raise ValueError("radius_um must be positive and min_shared_frames at least 1")
    for name, value in {
        "min_close_fraction": min_close_fraction,
        "min_exclusive_fraction": min_exclusive_fraction,
        "min_identity_fraction": min_identity_fraction,
    }.items():
        if not 0.0 < value <= 1.0:
            raise ValueError(f"{name} must be in the interval (0, 1]")

    candidates = [
        candidate
        for candidate in _candidate_pairs(
            frame_data, radius_um=radius_um, min_shared_frames=min_shared_frames
        )
        if candidate.close_fraction >= min_close_fraction
        and candidate.exclusive_fraction >= min_exclusive_fraction
        and candidate.identity_fraction >= min_identity_fraction
    ]

    selected: list[PairCandidate] = []
    used_nk: set[str] = set()
    used_targets: set[str] = set()
    for candidate in sorted(candidates, key=lambda item: item.score, reverse=True):
        if candidate.nk_id in used_nk or candidate.target_id in used_targets:
            continue
        selected.append(candidate)
        used_nk.add(candidate.nk_id)
        used_targets.add(candidate.target_id)
    return selected


def _write_pair(
    frame_data: pd.DataFrame,
    candidate: PairCandidate,
    output_path: Path,
    pair_number: int,
) -> None:
    selected = frame_data[
        frame_data["cell_id"].isin([candidate.nk_id, candidate.target_id])
    ].copy()
    shared_frames = (
        selected.groupby("cell_id")["frame"].apply(set).loc[[candidate.nk_id, candidate.target_id]]
    )
    common_frames = shared_frames.iloc[0] & shared_frames.iloc[1]
    selected = selected[selected["frame"].isin(common_frames)].copy()
    selected["pair_id"] = f"pair_{pair_number:03d}"
    selected["pair_role"] = np.where(
        selected["cell_id"] == candidate.nk_id, "NK", "target"
    )
    target_positions = (
        selected[selected["pair_role"] == "target"][["frame", "x", "y"]]
        .rename(columns={"x": "target_x", "y": "target_y"})
    )
    selected = selected.merge(target_positions, on="frame", how="left")
    selected["relative_x_um"] = selected["x"] - selected["target_x"]
    selected["relative_y_um"] = selected["y"] - selected["target_y"]
    selected["distance_to_target_um"] = np.hypot(
        selected["relative_x_um"], selected["relative_y_um"]
    )
    selected.to_csv(output_path, index=False)


def select_file(
    input_path: Path,
    output_dir: Path,
    *,
    radius_um: float = 20.0,
    min_shared_frames: int = 20,
    min_close_fraction: float = 0.8,
    min_exclusive_fraction: float = 0.8,
    min_identity_fraction: float = 0.8,
) -> list[PairCandidate]:
    """Select and write one CSV per pair, plus a pair manifest."""
    frame_data = pd.read_csv(input_path)
    pairs = find_pairs(
        frame_data,
        radius_um=radius_um,
        min_shared_frames=min_shared_frames,
        min_close_fraction=min_close_fraction,
        min_exclusive_fraction=min_exclusive_fraction,
        min_identity_fraction=min_identity_fraction,
    )
    pair_dir = output_dir / input_path.stem
    pair_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = pair_dir / "pairs.csv"
    with manifest_path.open("w", newline="") as manifest_file:
        writer = csv.DictWriter(
            manifest_file,
            fieldnames=[
                "pair_id",
                "nk_id",
                "target_id",
                "shared_frames",
                "close_fraction",
                "exclusive_fraction",
                "identity_fraction",
                "median_distance_um",
                "trajectory_file",
            ],
        )
        writer.writeheader()
        for pair_number, candidate in enumerate(pairs, start=1):
            pair_filename = f"pair_{pair_number:03d}.csv"
            _write_pair(
                frame_data,
                candidate,
                pair_dir / pair_filename,
                pair_number,
            )
            writer.writerow(
                {
                    "pair_id": f"pair_{pair_number:03d}",
                    "nk_id": candidate.nk_id,
                    "target_id": candidate.target_id,
                    "shared_frames": candidate.shared_frames,
                    "close_fraction": candidate.close_fraction,
                    "exclusive_fraction": candidate.exclusive_fraction,
                    "identity_fraction": candidate.identity_fraction,
                    "median_distance_um": candidate.median_distance_um,
                    "trajectory_file": pair_filename,
                }
            )
    return pairs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Cleaned trajectory CSV")
    parser.add_argument("-o", "--output-dir", type=Path, default=Path("experimental_data/pairs"))
    parser.add_argument("--radius-um", type=float, default=20.0)
    parser.add_argument("--min-shared-frames", type=int, default=20)
    parser.add_argument("--min-close-fraction", type=float, default=0.8)
    parser.add_argument("--min-exclusive-fraction", type=float, default=0.8)
    parser.add_argument("--min-identity-fraction", type=float, default=0.8)
    args = parser.parse_args()
    pairs = select_file(
        args.input,
        args.output_dir,
        radius_um=args.radius_um,
        min_shared_frames=args.min_shared_frames,
        min_close_fraction=args.min_close_fraction,
        min_exclusive_fraction=args.min_exclusive_fraction,
        min_identity_fraction=args.min_identity_fraction,
    )
    print(f"Selected {len(pairs)} one-NK/one-target pairs")


if __name__ == "__main__":
    main()
