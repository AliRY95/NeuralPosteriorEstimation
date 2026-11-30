"""Train a four-parameter posterior conditioned on 1-5 stationary targets."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from sbi.inference import NPE
from sbi.neural_nets import posterior_nn
from sbi.utils import BoxUniform

from multitarget_model import (
    MAX_TARGETS,
    RAW_SCHEMA,
    SEQUENCE_LENGTH,
    SUMMARY_INPUT_LENGTH,
    SUMMARY_SCHEMA,
    raw_input_length,
    simulate_dataset,
)
from restartNetwork import save_posterior_flattened

LOW = np.array([1.0, 0.1, 1.0, 0.01], dtype=np.float32)
HIGH = np.array([4.0, 0.3, 80.0, 3.0], dtype=np.float32)


def make_dataset(
    n: int,
    *,
    seed: int,
    radius: float,
    workers: int,
    target_L_mode: str = "direct",
    turn_bias_mode: str = "legacy",
    feature_mode: str = "raw",
    sequence_length: int = SEQUENCE_LENGTH,
    position_noise: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    theta = rng.uniform(LOW, HIGH, size=(n, 4)).astype(np.float32)
    counts = np.arange(n) % MAX_TARGETS + 1
    rng.shuffle(counts)
    x = simulate_dataset(
        theta,
        counts,
        radius=radius,
        seed=seed,
        workers=workers,
        target_L_mode=target_L_mode,
        turn_bias_mode=turn_bias_mode,
        feature_mode=feature_mode,
        sequence_length=sequence_length,
        position_noise=position_noise,
    )
    return theta, x, counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-sim", type=int, default=200_000)
    parser.add_argument("--n-validation", type=int, default=2_000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--torch-threads", type=int, default=2)
    parser.add_argument("--radius-um", type=float, default=80.0)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--max-epochs", type=int, default=25)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--target-L-mode",
        choices=("physical_length", "direct", "legacy"),
        default="physical_length",
    )
    parser.add_argument("--turn-bias-mode", choices=("wrapped", "legacy"), default="wrapped")
    parser.add_argument("--feature-mode", choices=("summary", "raw"), default="summary")
    parser.add_argument("--density-estimator", choices=("nsf", "maf"), default="nsf")
    parser.add_argument("--sequence-length", type=int, default=SEQUENCE_LENGTH)
    parser.add_argument(
        "--position-noise",
        type=float,
        default=0.01,
        help="noise on every recorded coordinate, relative to the speed s",
    )
    parser.add_argument("--save", type=Path, default=Path("NN/multitarget_summary"))
    args = parser.parse_args()
    if (
        args.n_sim < 10
        or args.n_validation < MAX_TARGETS
        or args.sequence_length < 2
        or min(args.workers, args.torch_threads, args.batch_size, args.max_epochs, args.patience)
        < 1
        or args.seed < 0
        or not np.isfinite(args.radius_um)
        or args.radius_um <= 0
        or not np.isfinite(args.position_noise)
        or args.position_noise < 0
    ):
        parser.error(
            "sample sizes, sequence length, workers, threads, radius, epochs and batch size "
            "must be positive, and the position noise must not be negative"
        )
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is not available")

    torch.set_num_threads(args.torch_threads)
    torch.manual_seed(args.seed)
    start = time.monotonic()
    print(
        f"Simulating {args.n_sim:,} training trajectories with {args.workers} workers", flush=True
    )
    theta, observations, counts = make_dataset(
        args.n_sim,
        seed=args.seed,
        radius=args.radius_um,
        workers=args.workers,
        target_L_mode=args.target_L_mode,
        turn_bias_mode=args.turn_bias_mode,
        feature_mode=args.feature_mode,
        sequence_length=args.sequence_length,
        position_noise=args.position_noise,
    )
    print(f"Training simulations complete in {time.monotonic() - start:.1f}s", flush=True)
    print(f"Simulating {args.n_validation:,} independent validation trajectories", flush=True)
    val_theta, val_x, val_counts = make_dataset(
        args.n_validation,
        seed=args.seed + 1_000_000,
        radius=args.radius_um,
        workers=args.workers,
        target_L_mode=args.target_L_mode,
        turn_bias_mode=args.turn_bias_mode,
        feature_mode=args.feature_mode,
        sequence_length=args.sequence_length,
        position_noise=args.position_noise,
    )
    prior = BoxUniform(
        torch.tensor(LOW, device=args.device),
        torch.tensor(HIGH, device=args.device),
        device=args.device,
    )
    builder = posterior_nn(model=args.density_estimator, z_score_x="independent")
    inference = NPE(prior=prior, density_estimator=builder, device=args.device)
    print(
        f"Training {args.density_estimator.upper()} on {args.device}; "
        f"at most {args.max_epochs} epochs",
        flush=True,
    )
    flow = inference.append_simulations(
        torch.from_numpy(theta), torch.from_numpy(observations), data_device="cpu"
    ).train(
        training_batch_size=args.batch_size,
        stop_after_epochs=args.patience,
        max_num_epochs=args.max_epochs,
        show_train_summary=True,
    )
    flow.eval()
    scores = []
    with torch.no_grad():
        for start_index in range(0, args.n_validation, args.batch_size):
            batch_theta = torch.from_numpy(val_theta[start_index : start_index + args.batch_size])
            batch_x = torch.from_numpy(val_x[start_index : start_index + args.batch_size])
            score = flow.log_prob(batch_theta.to(args.device).unsqueeze(0), batch_x.to(args.device))
            scores.extend(score.detach().cpu().reshape(-1).tolist())
    scores_array = np.asarray(scores)
    if len(scores_array) != args.n_validation or not np.isfinite(scores_array).all():
        raise RuntimeError("Held-out posterior log probabilities are missing or non-finite")
    metrics = {
        "n_validation": args.n_validation,
        "mean_log_probability": float(scores_array.mean()),
        "mean_log_probability_by_count": {
            str(count): float(scores_array[val_counts == count].mean())
            for count in range(1, MAX_TARGETS + 1)
        },
    }
    config = {
        "field_type": "cancer",
        "target_L_mode": args.target_L_mode,
        "turn_bias_mode": args.turn_bias_mode,
        "target_Q": 0.01,
        "lambda_": 1.0,
        "sequence_length": args.sequence_length,
        "T_max": args.sequence_length - 1,
        "initial_position": [0.0, 0.0],
        "initial_heading": "uniform_0_2pi",
        "target_placement": "uniform_area_disk_centered_at_initial_nk",
        "target_radius_um": args.radius_um,
        "position_noise": args.position_noise,
        "target_count_min": 1,
        "target_count_max": MAX_TARGETS,
        "target_counts_training": {
            str(count): int(np.sum(counts == count)) for count in range(1, MAX_TARGETS + 1)
        },
        "feature_mode": args.feature_mode,
        "density_estimator": args.density_estimator,
        "input_schema": SUMMARY_SCHEMA if args.feature_mode == "summary" else RAW_SCHEMA,
        "n_simulations": args.n_sim,
        "seed": args.seed,
        "max_epochs": args.max_epochs,
        "patience": args.patience,
        "batch_size": args.batch_size,
        "device": args.device,
        "heldout": metrics,
    }
    flow.cpu()
    prior_cpu = BoxUniform(torch.tensor(LOW), torch.tensor(HIGH))
    input_length = (
        SUMMARY_INPUT_LENGTH
        if args.feature_mode == "summary"
        else raw_input_length(args.sequence_length)
    )
    path = save_posterior_flattened(
        args.save,
        prior_cpu,
        flow,
        input_length=input_length,
        field_type="multi_target_cancer",
        sim_cfg=config,
        density_estimator_type=args.density_estimator,
    )
    print(f"Held-out log probability: {json.dumps(metrics, sort_keys=True)}")
    print(
        f"Saved multi-target model to {path}; elapsed {time.monotonic() - start:.1f}s", flush=True
    )


if __name__ == "__main__":
    main()
