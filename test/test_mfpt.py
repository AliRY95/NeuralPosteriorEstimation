#!/usr/bin/env python3
"""Load a saved transformer posterior and compare Mean First Passage Time (MFPT).

For each of N test cases, simulates true trajectories/parameters, infers a
posterior mean estimate, then compares MFPT to the cancer target computed
from walkers simulated under the true parameters vs. the estimated ones.
"""

import argparse
import json
from pathlib import Path

import torch
from sbi.utils import BoxUniform

from restartNetwork import load_posterior_transformer
from test.posterior_test import eval_accuracy_trajectory


def _resolve_checkpoint_path(path: Path) -> Path:
    if path.is_dir():
        candidates = sorted(path.glob("posterior_trans_*.pt"))
        if candidates:
            return candidates[0]
        legacy = path / "posterior_trans.pt"
        if legacy.exists():
            return legacy
        raise FileNotFoundError(f"No posterior checkpoint found inside: {path}")
    return path


def main():
    parser = argparse.ArgumentParser(
        description="Load a saved posterior and compare MFPT between true and estimated parameters."
    )
    parser.add_argument(
        "-l",
        "--load",
        type=str,
        required=True,
        help="Path to saved checkpoint (dir or .pt file)",
    )
    parser.add_argument("-n", "--num-test", type=int, default=200, help="Number of test cases")
    parser.add_argument(
        "--capture-radius", type=float, default=None,
        help="Distance to target counted as arrival (auto-derived if omitted)",
    )
    parser.add_argument(
        "--n-repeats",
        type=int,
        default=50,
        help="Walkers simulated per test case per MFPT estimate",
    )
    parser.add_argument(
        "-o",
        "--out-csv",
        type=str,
        default="data/mfpt_results.csv",
        help="Output CSV path",
    )
    args = parser.parse_args()

    ckpt_path = _resolve_checkpoint_path(Path(args.load))
    meta_path = ckpt_path.with_suffix(".json")
    if not meta_path.exists():
        raise FileNotFoundError(f"Metadata sidecar not found: {meta_path}")
    with meta_path.open() as f:
        meta = json.load(f)

    field_type = meta.get("field_type", "linear")
    if field_type != "cancer":
        raise ValueError(
            f"MFPT evaluation requires a 'cancer' field checkpoint (got '{field_type}')."
        )

    sim_cfg = meta.get("sim_cfg")
    if sim_cfg is None:
        raise KeyError(
            "Checkpoint metadata missing 'sim_cfg'. Retrain and save with the updated "
            "save_posterior_transformer (which now stores sim_cfg) to use this script."
        )

    theta_min = torch.tensor(meta["theta_min"])
    theta_max = torch.tensor(meta["theta_max"])
    prior = BoxUniform(theta_min, theta_max)

    posterior = load_posterior_transformer(ckpt_path, prior)

    eval_accuracy_trajectory(
        args.num_test,
        sim_cfg,
        prior,
        posterior,
        out_csv=args.out_csv,
        flatten=False,
        mfpt_capture_radius=args.capture_radius,
        mfpt_n_repeats=args.n_repeats,
    )


if __name__ == "__main__":
    main()
