"""Infer shared parameters from one NK trajectory and known stationary targets."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch
from sbi.utils import BoxUniform

from multitarget_model import (
    RAW_SCHEMA,
    SEQUENCE_LENGTH,
    SUMMARY_INPUT_LENGTH,
    SUMMARY_SCHEMA,
    encode_observation,
    encode_summary,
    raw_input_length,
)
from restartNetwork import load_posterior_flattened


def load_scene(
    trajectory_path: Path,
    targets_path: Path,
    radius: float,
    *,
    feature_mode: str = "raw",
    sequence_length: int = SEQUENCE_LENGTH,
) -> torch.Tensor:
    """Load x/y coordinates in a common frame and encode for the multi-target model."""
    trajectory = pd.read_csv(trajectory_path)
    targets = pd.read_csv(targets_path)
    if not {"x", "y"}.issubset(trajectory.columns) or not {"x", "y"}.issubset(targets.columns):
        raise ValueError("trajectory and target CSVs must each contain x and y columns")
    time_column = "time_s" if "time_s" in trajectory else "frame"
    if time_column not in trajectory:
        raise ValueError("trajectory CSV must contain time_s or frame")
    trajectory = trajectory.sort_values(time_column)
    if feature_mode == "summary":
        encoder = encode_summary
    elif feature_mode == "raw":
        encoder = encode_observation
    else:
        raise ValueError("feature_mode must be 'raw' or 'summary'")
    encoded = encoder(
        trajectory[time_column].to_numpy(dtype=float),
        trajectory[["x", "y"]].to_numpy(dtype=float),
        targets[["x", "y"]].to_numpy(dtype=float),
        radius=radius,
        sequence_length=sequence_length,
    )
    return torch.from_numpy(encoded).unsqueeze(0)


def infer(
    checkpoint_path: Path,
    trajectory_path: Path,
    targets_path: Path,
    *,
    sample_count: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if sample_count < 2:
        raise ValueError("at least two posterior samples are required")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if checkpoint.get("field_type") != "multi_target_cancer":
        raise ValueError("checkpoint is not a multi-target cancer posterior")
    config = checkpoint.get("sim_cfg")
    if not isinstance(config, dict):
        raise ValueError("checkpoint is missing sim_cfg")
    sequence_length = int(
        config.get("sequence_length", int(config.get("T_max", SEQUENCE_LENGTH - 1)) + 1)
    )
    schema = config.get("input_schema")
    if schema == SUMMARY_SCHEMA:
        feature_mode, expected_length = "summary", SUMMARY_INPUT_LENGTH
    elif schema == RAW_SCHEMA:
        feature_mode, expected_length = "raw", raw_input_length(sequence_length)
    else:
        raise ValueError("checkpoint is missing the expected multi-target input schema")
    if checkpoint.get("input_length") != expected_length:
        raise ValueError("checkpoint has an incompatible multi-target input length")
    radius = float(config["target_radius_um"])
    observation = load_scene(
        trajectory_path,
        targets_path,
        radius,
        feature_mode=feature_mode,
        sequence_length=sequence_length,
    )
    prior = BoxUniform(
        torch.tensor(checkpoint["theta_min"], dtype=torch.float32),
        torch.tensor(checkpoint["theta_max"], dtype=torch.float32),
    )
    posterior = load_posterior_flattened(checkpoint_path, prior)
    torch.manual_seed(seed)
    samples = posterior.sample((sample_count,), x=observation).detach().cpu()
    if samples.shape != (sample_count, 4) or not torch.isfinite(samples).all():
        raise RuntimeError("posterior returned invalid or incorrectly shaped samples")
    names = ["kappa", "d_tau", "target_L", "s"]
    summary = pd.DataFrame(
        [
            {
                "parameter": name,
                "mean": float(samples[:, i].mean()),
                "std": float(samples[:, i].std(unbiased=True)),
                "median": float(samples[:, i].median()),
                "q05": float(torch.quantile(samples[:, i], 0.05)),
                "q95": float(torch.quantile(samples[:, i], 0.95)),
            }
            for i, name in enumerate(names)
        ]
    )
    return summary, pd.DataFrame(samples.numpy(), columns=names)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("NN/multitarget_summary/posterior_flat_multi_target_cancer.pt"),
    )
    parser.add_argument("--trajectory", type=Path, required=True)
    parser.add_argument("--targets", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=1_000)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("experimental_data/multitarget_inference_summary.csv"),
    )
    parser.add_argument(
        "--samples-output",
        type=Path,
        default=Path("experimental_data/multitarget_inference_samples.csv"),
    )
    args = parser.parse_args()
    summary, samples = infer(
        args.checkpoint, args.trajectory, args.targets, sample_count=args.samples, seed=args.seed
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.samples_output.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output, index=False)
    samples.to_csv(args.samples_output, index=False)
    print(summary.to_string(index=False))
    print(f"Saved summary to {args.output} and posterior samples to {args.samples_output}")


if __name__ == "__main__":
    main()
