"""Train a flattened MAF on target-centered experimental-style simulations."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sbi.inference import NPE
from sbi.neural_nets import posterior_nn
from sbi.utils import BoxUniform

from restartNetwork import save_posterior_flattened
from simulator_trajectory import simulate_population


def simulate_batch(theta: torch.Tensor, distances: np.ndarray, config: dict) -> torch.Tensor:
    traces = []
    for index, params in enumerate(theta):
        sim_theta = {
            "kappa": float(params[0]),
            "d_tau": float(params[1]),
            "target_L": float(params[2]),
        }
        local_config = dict(config)
        local_config["s"] = float(params[3])
        local_config["initial_x"] = -float(distances[index])
        local_config["initial_y"] = 0.0
        local_config["seed"] = int(config["seed"]) + index
        trajectory = simulate_population(sim_theta, local_config)[0]
        time = np.linspace(0.0, 1.0, int(config["T_max"]))
        sample_times = time * float(config["T_max"])
        x = np.interp(sample_times, trajectory.t, trajectory.x)
        y = np.interp(sample_times, trajectory.t, trajectory.y)
        traces.append(
            torch.tensor(
                np.column_stack((x, y, time)),
                dtype=torch.float32,
            )
        )
    return torch.stack(traces)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--observations",
        type=Path,
        default=Path("experimental_data/experimental_model_data.csv"),
    )
    parser.add_argument("--n-sim", type=int, default=2_000)
    parser.add_argument("--save", type=Path, default=Path("NN/experimental"))
    args = parser.parse_args()
    observations = pd.read_csv(args.observations)
    distances = observations.groupby("pair_id")["initial_distance_um"].first().to_numpy(float)
    if len(distances) == 0:
        raise ValueError("No experimental initial distances found")
    seed = 123
    torch.manual_seed(seed)
    np.random.seed(seed)
    prior = BoxUniform(
        torch.tensor([1.0, 0.1, 1.0, 0.01]),
        torch.tensor([4.0, 0.3, 80.0, 3.0]),
    )
    config = {
        "N_pop": 1,
        "T_max": 50.0,
        "field_type": "cancer",
        "target_L_mode": "direct",
        "target_Q": 0.01,
        "target_x0": 0.0,
        "target_y0": 0.0,
        "lambda_": 1.0,
        "theta_init": 0.0,
        "seed": seed,
        "observation_sampling": "uniform_including_t0",
    }
    theta = prior.sample((args.n_sim,))
    sampled_distances = np.random.default_rng(seed).choice(distances, size=args.n_sim, replace=True)
    x = simulate_batch(theta, sampled_distances, config).reshape(args.n_sim, -1)
    builder = posterior_nn(model="maf", z_score_x="independent", z_score_y="independent")
    inference = NPE(prior=prior, density_estimator=builder)
    flow = inference.append_simulations(theta, x).train()
    save_posterior_flattened(
        args.save,
        prior,
        flow,
        input_length=x.shape[1],
        field_type="experimental_cancer",
        sim_cfg=config,
    )
    print(f"Trained on {args.n_sim} simulations and saved {args.save}")


if __name__ == "__main__":
    main()
