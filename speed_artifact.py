"""Can a network read target_L from the speed in noise-free walks with one target? It can.

The walker slows down near a target by a factor of about 1 - 1e-4 K1(r / L). That is far below any
measurement noise, so it is no information about real cells. Noise-free positions show it though,
and a network that sees the step lengths on a fine enough scale reads target_L from them. With one
target the turns carry no information about target_L, so everything a network learns here comes
from the slow-down.

This script trains a small network on the steps of walks with one target, with noise of several
sizes added to the positions, and writes the error of target_L to data/speed_artifact.json. The
57 summaries and the graph embedding do not see the steps on that scale.

    python speed_artifact.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from multitarget_model import SEQUENCE_LENGTH, simulate_dataset
from resumable import write_json
from simulator_trajectory import SLOW_DOWN_RADIUS
from train_multitarget_model import HIGH, LOW

SIM = {"radius": 80.0, "target_L_mode": "physical_length", "turn_bias_mode": "wrapped"}
NOISES = (0.0, 1e-4, 1e-3, 1e-2, 0.1)
STEPS = 20  # number of the cleanest steps that the network sees
TRAIN_SEED, TEST_SEED = 6_100_000, 6_200_000


def walks(count: int, seed: int, workers: int):
    """Raw observations and parameters of walks with one target, drawn like the training walks."""
    theta = np.random.default_rng(seed).uniform(LOW, HIGH, (count, 4)).astype(np.float32)
    x = simulate_dataset(
        theta, np.ones(count, dtype=int), seed=seed, workers=workers, feature_mode="raw", **SIM
    )
    return x, theta


def features(x: np.ndarray, noise: float, rng: np.random.Generator) -> np.ndarray:
    """The ``STEPS`` steps whose length is closest to the longest one, and the target's distance.

    The step length enters as the relative shortfall from the longest step, multiplied by K1(1e-4),
    which makes the slow-down of order one. Steps that contain a turn fall short by far more.
    """
    nk = x[:, : SEQUENCE_LENGTH * 3].reshape(len(x), SEQUENCE_LENGTH, 3)[..., :2].astype(float)
    target = x[:, SEQUENCE_LENGTH * 3 :].reshape(len(x), -1, 3)[:, 0, :2].astype(float)
    nk = nk + noise * rng.normal(size=nk.shape)
    step = np.linalg.norm(np.diff(nk, axis=1), axis=-1)
    longest = np.maximum(step.max(axis=1, keepdims=True), 1e-12)
    shortfall = -np.log(np.maximum(step / longest, 1e-12)) / SLOW_DOWN_RADIUS
    distance = np.linalg.norm(nk[:, :-1] - target[:, None], axis=-1)
    # Steps on the same straight segment tie up to rounding: round, and sort stably by time.
    order = np.argsort(np.round(shortfall, 6), axis=1, kind="stable")[:, :STEPS]
    shortfall = np.take_along_axis(shortfall, order, 1)
    distance = np.maximum(np.take_along_axis(distance, order, 1), 1e-6)
    parts = (
        np.log10(shortfall + 1e-2),
        np.log(distance / longest),
        np.log(distance),
        np.log(longest),
    )
    return np.concatenate(parts, axis=1).astype(np.float32)


def fit_and_score(train, test, noise: float, epochs: int, seed: int = 0) -> dict:
    """RMSE of target_L of a small network on the test walks, after training on the others."""
    (x, theta), (test_x, test_theta) = train, test
    inputs = features(x, noise, np.random.default_rng([seed, 1]))
    test_inputs = features(test_x, noise, np.random.default_rng([seed, 2]))
    mean, spread = inputs.mean(axis=0), inputs.std(axis=0) + 1e-6
    middle, sd = (LOW[2] + HIGH[2]) / 2, (HIGH[2] - LOW[2]) / np.sqrt(12.0)
    scaled = lambda a: torch.from_numpy(((a - mean) / spread).clip(-5, 5).astype(np.float32))  # noqa: E731
    a, b = scaled(inputs), scaled(test_inputs)
    goal = torch.from_numpy(((theta[:, 2] - middle) / sd).astype(np.float32))
    torch.manual_seed(seed)
    network = torch.nn.Sequential(
        torch.nn.Linear(a.shape[1], 128),
        torch.nn.GELU(),
        torch.nn.Linear(128, 128),
        torch.nn.GELU(),
        torch.nn.Linear(128, 1),
    )
    optimizer = torch.optim.Adam(network.parameters(), lr=2e-3)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    for _ in range(epochs):
        for batch in torch.randperm(len(a)).split(512):
            loss = (network(a[batch])[:, 0] - goal[batch]).square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        schedule.step()
    with torch.no_grad():
        guess = network(b)[:, 0].numpy() * sd + middle
    error = guess - test_theta[:, 2]
    return {
        "noise": noise,
        "rmse": float(np.sqrt(np.mean(error**2))),
        "prior_mean_guess": float(np.sqrt(np.mean((middle - test_theta[:, 2]) ** 2))),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=int, default=40_000, help="number of training walks")
    parser.add_argument("--test", type=int, default=2000, help="number of test walks")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--output", type=Path, default=Path("data/speed_artifact.json"))
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    train = walks(args.train, TRAIN_SEED, args.workers)
    test = walks(args.test, TEST_SEED, args.workers)
    rows = [fit_and_score(train, test, noise, args.epochs) for noise in NOISES]
    report = {
        "targets": 1,
        "train_walks": args.train,
        "test_walks": args.test,
        "noise_unit": "distance units of the simulator; a step is at most 3",
        "results": rows,
    }
    write_json(args.output, report)
    for row in rows:
        print(row)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
