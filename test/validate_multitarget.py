"""Measure marginal posterior interval coverage on fresh synthetic scenes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sbi.utils import BoxUniform

from multitarget_model import SEQUENCE_LENGTH, SUMMARY_SCHEMA, simulate_dataset
from posterior_scoring import rmse, score_posterior
from restartNetwork import load_posterior_flattened
from train_multitarget_model import HIGH, LOW, make_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("NN/multitarget_summary/posterior_flat_multi_target_cancer.pt"),
    )
    parser.add_argument("--scenes", type=int, default=300)
    parser.add_argument("--draws", type=int, default=512)
    parser.add_argument("--seed", type=int, default=3_000_999)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--target-count", type=int, choices=range(1, 6), default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    if args.scenes < 5 or args.draws < 30 or args.seed < 0 or args.workers < 1:
        parser.error("at least 5 scenes, 30 draws, a nonnegative seed and 1 worker are required")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = checkpoint.get("sim_cfg")
    if checkpoint.get("field_type") != "multi_target_cancer" or not isinstance(config, dict):
        raise ValueError("checkpoint is not a multi-target cancer posterior")
    if args.seed in (config["seed"], config["seed"] + 1_000_000):
        raise ValueError("validation seed must differ from training and held-out log-score seeds")
    if not (
        np.array_equal(np.asarray(checkpoint["theta_min"], dtype=np.float32), LOW)
        and np.array_equal(np.asarray(checkpoint["theta_max"], dtype=np.float32), HIGH)
    ):
        raise ValueError("validation simulator prior does not match the checkpoint prior")
    torch.set_num_threads(2)
    feature_mode = config.get(
        "feature_mode",
        "summary" if config.get("input_schema") == SUMMARY_SCHEMA else "raw",
    )
    sequence_length = int(
        config.get("sequence_length", int(config.get("T_max", SEQUENCE_LENGTH - 1)) + 1)
    )
    simulation_options = {
        "seed": args.seed,
        "radius": float(config["target_radius_um"]),
        "workers": args.workers,
        "target_L_mode": config["target_L_mode"],
        "turn_bias_mode": config.get("turn_bias_mode", "legacy"),
        "feature_mode": feature_mode,
        "sequence_length": sequence_length,
        # Checkpoints from before position noise existed were trained without it.
        "position_noise": float(config.get("position_noise", 0.0)),
    }
    if args.target_count is None:
        theta, observations, counts = make_dataset(args.scenes, **simulation_options)
    else:
        rng = np.random.default_rng(args.seed)
        theta = rng.uniform(LOW, HIGH, size=(args.scenes, 4)).astype(np.float32)
        counts = np.full(args.scenes, args.target_count)
        observations = simulate_dataset(theta, counts, **simulation_options)
    low = torch.tensor(checkpoint["theta_min"], dtype=torch.float32)
    high = torch.tensor(checkpoint["theta_max"], dtype=torch.float32)
    posterior = load_posterior_flattened(args.checkpoint, BoxUniform(low, high))
    flow = getattr(posterior.potential_fn, "posterior_estimator", None)
    if flow is None:
        raise TypeError("loaded posterior does not expose a density estimator")
    scores = score_posterior(
        flow.eval(), theta, observations, low, high, draws=args.draws, seed=args.seed
    )
    errors, baseline_errors = scores["error"], (LOW + HIGH) / 2 - theta
    names = ("kappa", "d_tau", "target_L", "s")

    def named(values: np.ndarray) -> dict[str, float]:
        return dict(zip(names, values.tolist(), strict=True))

    result = {
        "checkpoint": str(args.checkpoint),
        "method": "90% marginal intervals from prior-rejected independent flow draws",
        "scenes": args.scenes,
        "draws_per_scene": args.draws,
        "target_count": args.target_count,
        "seed": args.seed,
        "accepted_fraction_min": float(scores["accepted"].min()),
        "accepted_fraction_median": float(np.median(scores["accepted"])),
        "failed_scenes": int(np.sum(scores["accepted"] == 0)),
        "rmse": named(rmse(errors)),
        "prior_midpoint_rmse": named(rmse(baseline_errors)),
        "rmse_by_target_count": {
            str(count): named(rmse(errors[counts == count])) for count in np.unique(counts)
        },
        "coverage": named(scores["covered"].mean(axis=0)),
        "coverage_by_target_count": {
            str(count): named(scores["covered"][counts == count].mean(axis=0))
            for count in np.unique(counts)
        },
    }
    output = args.output or args.checkpoint.with_suffix(".validation.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    print(f"Saved validation report to {output}")


if __name__ == "__main__":
    main()
