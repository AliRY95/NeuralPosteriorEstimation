"""Compare saved posteriors on held-out one-target simulations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sbi.inference.posteriors.mcmc_posterior import MCMCPosterior
from sbi.utils import BoxUniform

from multitarget_model import encode_observation, simulate_dataset
from restartNetwork import load_posterior_flattened
from simulator_trajectory import simulate_codling_walk

NAMES = ("kappa", "d_tau", "target_L", "s")


def posterior_metrics(checkpoint: Path, inputs: np.ndarray, theta: np.ndarray, seed: int) -> dict:
    metadata = torch.load(checkpoint, map_location="cpu", weights_only=False)
    low = torch.tensor(metadata["theta_min"], dtype=torch.float32)
    high = torch.tensor(metadata["theta_max"], dtype=torch.float32)
    posterior = load_posterior_flattened(checkpoint, BoxUniform(low, high))
    if not isinstance(posterior, MCMCPosterior):
        raise TypeError("loaded posterior must support MCMC sampling")
    flow = getattr(posterior.potential_fn, "posterior_estimator", None)
    if flow is None:
        raise TypeError("loaded posterior does not expose a density estimator")
    flow.eval()
    torch.manual_seed(seed)
    predictions, covered, acceptance = [], [], []
    fallback_count = 0
    with torch.no_grad():
        for start in range(0, len(theta), 32):
            batch = torch.from_numpy(inputs[start : start + 32])
            draws = flow.sample((512,), condition=batch)
            for index in range(len(batch)):
                candidates = draws[:, index, :]
                accepted = candidates[((candidates >= low) & (candidates <= high)).all(dim=1)]
                attempts = 512
                while len(accepted) < 64 and attempts < 8192:
                    candidates = flow.sample((512,), condition=batch[index : index + 1])[:, 0, :]
                    accepted = torch.cat(
                        (
                            accepted,
                            candidates[((candidates >= low) & (candidates <= high)).all(dim=1)],
                        )
                    )
                    attempts += 512
                acceptance.append(len(accepted) / attempts)
                if len(accepted) < 64:
                    fallback_count += 1
                    print(f"Using MCMC for low-acceptance scene {start + index}", flush=True)
                    accepted = posterior.sample(
                        (128,),
                        x=batch[index : index + 1],
                        num_chains=1,
                        warmup_steps=300,
                        thin=1,
                        show_progress_bars=False,
                    )
                    if accepted.shape != (128, 4) or not torch.isfinite(accepted).all():
                        raise RuntimeError(f"Invalid MCMC samples for scene {start + index}")
                estimate = accepted.mean(dim=0).numpy()
                bounds = torch.quantile(accepted, torch.tensor([0.05, 0.95]), dim=0).numpy()
                actual = theta[start + index]
                predictions.append(estimate)
                covered.append((actual >= bounds[0]) & (actual <= bounds[1]))
    errors = np.asarray(predictions) - theta
    coverage = np.asarray(covered).mean(axis=0)
    rmse = np.sqrt(np.mean(errors**2, axis=0))
    return {
        "rmse": dict(zip(NAMES, rmse.tolist(), strict=True)),
        "coverage_90": dict(zip(NAMES, coverage.tolist(), strict=True)),
        "median_acceptance": float(np.median(acceptance)),
        "mcmc_fallback_scenes": fallback_count,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", type=int, default=500)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20_261_116)
    parser.add_argument("--output", type=Path, default=Path("data/single_target_comparison.json"))
    args = parser.parse_args()
    if args.scenes < 1 or args.workers < 1 or args.seed < 0:
        parser.error("scenes and workers must be positive; seed must be nonnegative")
    torch.set_num_threads(2)
    old_path = Path("NN/experimental_final/posterior_flat_experimental_cancer.pt")
    new_path = Path("NN/multitarget/posterior_flat_multi_target_cancer.pt")
    old = torch.load(old_path, map_location="cpu", weights_only=False)
    new = torch.load(new_path, map_location="cpu", weights_only=False)
    if (
        old.get("field_type") != "experimental_cancer"
        or new.get("field_type") != "multi_target_cancer"
        or old["theta_min"] != new["theta_min"]
        or old["theta_max"] != new["theta_max"]
    ):
        raise ValueError("checkpoints must be compatible single- and multi-target models")
    config = old["sim_cfg"]
    radius = new["sim_cfg"]["target_radius_um"]
    distances = (
        pd.read_csv("experimental_data/experimental_model_data.csv")
        .groupby("pair_id")["initial_distance_um"]
        .first()
        .to_numpy(dtype=float)
    )
    if not len(distances) or not np.isfinite(distances).all() or distances.max() > radius:
        raise ValueError("experimental initial distances are unavailable or outside model radius")
    rng = np.random.default_rng(args.seed)
    theta = rng.uniform(old["theta_min"], old["theta_max"], size=(args.scenes, 4)).astype(
        np.float32
    )
    initial_distances = rng.choice(distances, size=args.scenes)
    rotations = rng.uniform(-np.pi, np.pi, size=args.scenes)
    old_training, old_inference, new_fixed, new_rotated = [], [], [], []
    for index, (params, distance, angle) in enumerate(
        zip(theta, initial_distances, rotations, strict=True)
    ):
        params_dict = dict(zip(NAMES[:3], params[:3].astype(float), strict=True))
        local_config = {
            **config,
            "initial_x": -float(distance),
            "initial_y": 0.0,
            "s": float(params[3]),
        }
        trajectory = simulate_codling_walk(
            params_dict,
            local_config,
            np.random.default_rng(np.random.SeedSequence([args.seed, index])),
        )
        times = np.arange(51, dtype=float)
        positions = np.column_stack(
            (
                np.interp(times, trajectory.t, trajectory.x),
                np.interp(times, trajectory.t, trajectory.y),
            )
        )
        normalized = np.linspace(0, 1, 50)
        old_training.append(np.column_stack((positions[1:], normalized)).ravel())
        old_inference.append(np.column_stack((positions[:50], normalized)).ravel())
        new_fixed.append(
            encode_observation(times[:50], positions[:50], np.zeros((1, 2)), radius=radius)
        )
        rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        new_rotated.append(
            encode_observation(
                times[:50], positions[:50] @ rotation.T, np.zeros((1, 2)), radius=radius
            )
        )

    random_theta = rng.uniform(new["theta_min"], new["theta_max"], size=(args.scenes, 4)).astype(
        np.float32
    )
    random_scenes = simulate_dataset(
        random_theta,
        np.ones(args.scenes, dtype=int),
        radius=radius,
        seed=args.seed + 1,
        workers=args.workers,
        target_L_mode=new["sim_cfg"]["target_L_mode"],
        turn_bias_mode=new["sim_cfg"].get("turn_bias_mode", "legacy"),
    )
    old_train = np.asarray(old_training, dtype=np.float32)
    old_input = np.asarray(old_inference, dtype=np.float32)
    fixed = np.asarray(new_fixed, dtype=np.float32)
    rotated = np.asarray(new_rotated, dtype=np.float32)
    rmse_prior = np.sqrt(
        np.mean(
            (theta - (np.array(old["theta_min"]) + np.array(old["theta_max"])) / 2) ** 2, axis=0
        )
    )
    random_midpoint = (np.array(new["theta_min"]) + np.array(new["theta_max"])) / 2
    random_rmse_prior = np.sqrt(np.mean((random_theta - random_midpoint) ** 2, axis=0))
    report = {
        "scenes_per_setting": args.scenes,
        "seed": args.seed,
        "description": (
            "One-target synthetic scenes with prior draws. Legacy geometry uses "
            "experimental starting distances and initial heading 0."
        ),
        "legacy_training_input": posterior_metrics(old_path, old_train, theta, args.seed + 2),
        "legacy_inference_input": posterior_metrics(old_path, old_input, theta, args.seed + 3),
        "multi_same_scenes": posterior_metrics(new_path, fixed, theta, args.seed + 4),
        "multi_same_scenes_rotated": posterior_metrics(new_path, rotated, theta, args.seed + 5),
        "multi_training_distribution": posterior_metrics(
            new_path, random_scenes, random_theta, args.seed + 6
        ),
        "legacy_geometry_prior_midpoint_rmse": dict(zip(NAMES, rmse_prior.tolist(), strict=True)),
        "multi_distribution_prior_midpoint_rmse": dict(
            zip(NAMES, random_rmse_prior.tolist(), strict=True)
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    print(f"Saved comparison to {args.output}")


if __name__ == "__main__":
    main()
