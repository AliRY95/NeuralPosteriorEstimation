"""Compare MFPTs for the experimental-style cancer model."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from simulator_trajectory import cancer_stopping_radius, mean_first_passage_time


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--observations",
        type=Path,
        default=Path("experimental_data/experimental_model_data.csv"),
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=Path("experimental_data/nk_inference_summary_experimental_model.csv"),
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("experimental_data/mfpt_experimental_model_comparison.csv"),
    )
    parser.add_argument("--repeats", type=int, default=100)
    args = parser.parse_args()

    observations = pd.read_csv(args.observations)
    summary = pd.read_csv(args.summary)
    frame_interval_s = float(observations.groupby("pair_id")["frame_interval_s"].first().median())
    pixel_radius_um = 0.8
    rows = []

    for pair_index, (pair_id, pair) in enumerate(observations.groupby("pair_id")):
        pair = pair.sort_values("frame_index")
        pair_parameters = summary[summary["pair_id"] == pair_id].set_index("parameter")["mean"]
        required = {"kappa", "d_tau", "target_L", "s"}
        if not required.issubset(pair_parameters.index):
            raise ValueError(f"Missing inferred parameters for {pair_id}")
        theta = {name: float(pair_parameters[name]) for name in ("kappa", "d_tau", "target_L")}
        speed = float(pair_parameters["s"])
        stopping_radius = cancer_stopping_radius(
            theta,
            {"field_type": "cancer", "target_L_mode": "direct"},
        )
        capture_radius_um = max(pixel_radius_um, stopping_radius)
        initial_distance = float(pair["initial_distance_um"].iloc[0])
        config = {
            "N_pop": args.repeats,
            "T_max": 50.0,
            "field_type": "cancer",
            "target_L_mode": "direct",
            "target_Q": 0.01,
            "target_x0": 0.0,
            "target_y0": 0.0,
            "lambda_": 1.0,
            "s": speed,
            "initial_x": -initial_distance,
            "initial_y": 0.0,
            "theta_init": 0.0,
            "seed": 1000 + pair_index,
        }
        simulated = mean_first_passage_time(
            theta,
            config,
            capture_radius=capture_radius_um,
            n_repeats=args.repeats,
        )
        empirical = pair[
            pair["x_relative_um"].pow(2) + pair["y_relative_um"].pow(2)
            <= capture_radius_um**2
        ]
        empirical_first = (
            float(empirical["frame_index"].iloc[0])
            / (len(pair) - 1)
            * float(pair["duration_s"].iloc[0])
            if not empirical.empty
            else np.nan
        )
        rows.append(
            {
                "pair_id": pair_id,
                "kappa": theta["kappa"],
                "d_tau": theta["d_tau"],
                "target_L": theta["target_L"],
                "s": speed,
                "initial_distance_um": initial_distance,
                "capture_radius_um": capture_radius_um,
                "frame_interval_s": frame_interval_s,
                "empirical_first_passage_s": empirical_first,
                "simulated_mfpt_frames": simulated["mfpt"],
                "simulated_mfpt_s": simulated["mfpt"] * frame_interval_s,
                "simulated_mfpt_capped_s": simulated["mfpt_capped"] * frame_interval_s,
                "simulated_arrival_fraction": simulated["arrival_fraction"],
            }
        )

    result = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    print("Using pair-specific posterior means.")
    print(result.to_string(index=False))
    print(f"Saved comparison to {args.output}")


if __name__ == "__main__":
    main()
