"""Infer simulator parameters from one translated NK trajectory."""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sbi.utils import BoxUniform

from restartNetwork import load_posterior_flattened, load_posterior_transformer


def load_observation(
    input_path: Path,
    *,
    pair_id: str | None,
    sequence_length: int,
) -> tuple[str, torch.Tensor]:
    """Load and interpolate one pair to the model's required sequence length."""
    data = pd.read_csv(input_path)
    has_translated = {"x_translated", "y_translated"}.issubset(data)
    has_relative = {"x_relative_um", "y_relative_um"}.issubset(data)
    if "pair_id" not in data or not (has_translated or has_relative):
        raise ValueError(
            "Observation CSV must contain pair_id and either translated or relative coordinates"
        )
    available = sorted(data["pair_id"].dropna().unique())
    if not available:
        raise ValueError("Observation CSV contains no pair trajectories")
    selected_id = pair_id or str(available[0])
    if selected_id not in available:
        raise ValueError(f"Unknown pair_id {selected_id!r}; available pairs: {available}")

    frame_column = "frame" if "frame" in data else "frame_index"
    trajectory = data[data["pair_id"] == selected_id].sort_values(frame_column)
    trajectory = trajectory.drop_duplicates(frame_column, keep="first")
    if len(trajectory) < 2:
        raise ValueError("At least two observations are required to interpolate a trajectory")
    if "time_s" in trajectory:
        time = trajectory["time_s"].to_numpy(dtype=float)
    elif "time_norm" in trajectory:
        time = trajectory["time_norm"].to_numpy(dtype=float)
    else:
        time = trajectory["frame"].to_numpy(dtype=float)
    if np.any(np.diff(time) <= 0):
        raise ValueError("Trajectory times must be strictly increasing")

    normalized_time = (time - time[0]) / (time[-1] - time[0])
    model_time = np.linspace(0.0, 1.0, sequence_length)
    x_columns = (
        ("x_relative_um", "y_relative_um")
        if has_relative
        else (
            "x_translated",
            "y_translated",
        )
    )
    x = np.interp(model_time, normalized_time, trajectory[x_columns[0]])
    y = np.interp(model_time, normalized_time, trajectory[x_columns[1]])
    observation = torch.tensor(
        np.column_stack((x, y, model_time)),
        dtype=torch.float32,
    ).unsqueeze(0)
    return selected_id, observation


def infer(
    checkpoint_path: Path,
    input_path: Path,
    *,
    pair_id: str | None = None,
    sample_count: int = 2_000,
    seed: int = 123,
) -> tuple[str, pd.DataFrame, torch.Tensor]:
    """Load a transformer posterior and infer parameters for one trajectory."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if checkpoint.get("field_type") == "multi_target_cancer":
        raise ValueError(
            "Multi-target checkpoints require exp_postprocessing.infer_multitarget_trajectory "
            "and observed target positions"
        )
    if (
        checkpoint.get("field_type") == "experimental_cancer"
        and (checkpoint.get("sim_cfg") or {}).get("observation_sampling") != "uniform_including_t0"
    ):
        warnings.warn(
            "This older experimental checkpoint was trained without the initial t=0 sample, "
            "but observations are resampled including t=0. Retraining is recommended.",
            UserWarning,
            stacklevel=2,
        )
    theta_min = checkpoint.get("theta_min")
    theta_max = checkpoint.get("theta_max")
    trans_cfg = checkpoint.get("trans_cfg")
    model = checkpoint.get("model", "maf+transformer")
    is_flattened = str(model).endswith("+flattened")
    if theta_min is None or theta_max is None:
        raise KeyError("Checkpoint must contain theta_min and theta_max")
    if not is_flattened and trans_cfg is None:
        raise KeyError("Transformer checkpoint missing trans_cfg")
    if len(theta_min) not in (2, 3, 4):
        raise ValueError("This script expects a two- or three-parameter checkpoint")
    if is_flattened:
        input_length = int(checkpoint["input_length"])
        if input_length % 3:
            raise ValueError("Flattened checkpoint input_length must be divisible by 3")
        sequence_length = input_length // 3
    else:
        sequence_length = int(trans_cfg["sequence_length"])
    selected_id, observation = load_observation(
        input_path,
        pair_id=pair_id,
        sequence_length=sequence_length,
    )
    prior = BoxUniform(
        torch.tensor(theta_min, dtype=torch.float32),
        torch.tensor(theta_max, dtype=torch.float32),
    )
    if is_flattened:
        observation = observation.reshape(1, -1)
        posterior = load_posterior_flattened(checkpoint_path, prior)
    else:
        posterior = load_posterior_transformer(checkpoint_path, prior)
    torch.manual_seed(seed)
    samples = posterior.sample((sample_count,), x=observation).detach().cpu()
    names = ["kappa", "d_tau", "target_L", "s"][: len(theta_min)]
    summary = pd.DataFrame(
        [
            {
                "pair_id": selected_id,
                "parameter": name,
                "mean": float(samples[:, index].mean()),
                "std": float(samples[:, index].std(unbiased=True)),
                "median": float(samples[:, index].median()),
                "q05": float(torch.quantile(samples[:, index], 0.05)),
                "q95": float(torch.quantile(samples[:, index], 0.95)),
                "prior_min": float(theta_min[index]),
                "prior_max": float(theta_max[index]),
            }
            for index, name in enumerate(names)
        ]
    )
    return selected_id, summary, samples


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("NN/posterior_trans.pt"))
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("experimental_data/nk_observations_fixed_target.csv"),
    )
    parser.add_argument("--pair-id", default=None, help="Pair to infer; defaults to the first pair")
    parser.add_argument(
        "--all-pairs",
        action="store_true",
        help="Infer every pair in the observation CSV",
    )
    parser.add_argument("--samples", type=int, default=2_000)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("experimental_data/nk_inference_summary.csv"),
    )
    parser.add_argument(
        "--samples-output",
        type=Path,
        default=Path("experimental_data/nk_inference_samples.csv"),
    )
    args = parser.parse_args()
    if args.samples < 2:
        parser.error("--samples must be at least 2")
    if args.all_pairs and args.pair_id is not None:
        parser.error("--all-pairs cannot be combined with --pair-id")
    if args.all_pairs:
        pair_ids = sorted(pd.read_csv(args.input)["pair_id"].dropna().unique())
    else:
        pair_ids = [args.pair_id]
    summaries = []
    sample_frames = []
    for pair_id in pair_ids:
        selected_id, summary, samples = infer(
            args.checkpoint,
            args.input,
            pair_id=pair_id,
            sample_count=args.samples,
            seed=args.seed,
        )
        summaries.append(summary)
        sample_frames.append(
            pd.DataFrame(
                {
                    "pair_id": selected_id,
                    "sample_id": np.arange(len(samples)),
                    **{
                        name: samples[:, index].numpy()
                        for index, name in enumerate(
                            ["kappa", "d_tau", "target_L", "s"][: samples.shape[1]]
                        )
                    },
                }
            )
        )
    summary = pd.concat(summaries, ignore_index=True)
    samples_frame = pd.concat(sample_frames, ignore_index=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output, index=False)
    args.samples_output.parent.mkdir(parents=True, exist_ok=True)
    samples_frame.to_csv(args.samples_output, index=False)
    print(summary.to_string(index=False))
    print(f"Inferred {len(pair_ids)} pair(s); summary written to {args.output}")
    print(f"Posterior samples written to {args.samples_output}")


if __name__ == "__main__":
    main()
