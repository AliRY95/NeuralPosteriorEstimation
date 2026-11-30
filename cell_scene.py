"""Scenes with several NK cells and several targets, where every cell has its own parameters.

Each NK cell has its own kappa, d_tau and speed, and each target its own decay length L. The NK
cells walk independently in the field of all targets, so every track carries information about
every target. Positions are recorded at integer times.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from itertools import repeat

import numpy as np

from multitarget_model import add_position_noise
from simulator_trajectory import simulate_codling_walk

MAX_NK = 6
MAX_TARGETS = 5
ALL_NK_COUNTS = tuple(range(1, MAX_NK + 1))
ALL_TARGET_COUNTS = tuple(range(1, MAX_TARGETS + 1))
RADIUS = 80.0
NK_LOW, NK_HIGH = np.array([1.0, 0.1, 0.3]), np.array([4.0, 0.3, 3.0])  # kappa, d_tau, s
LENGTH_LOW, LENGTH_HIGH = 1.0, 80.0


def _uniform_in_disk(rng: np.random.Generator, count: int) -> np.ndarray:
    radial = RADIUS * np.sqrt(rng.uniform(size=count))
    angles = rng.uniform(0.0, 2.0 * np.pi, size=count)
    return np.column_stack((radial * np.cos(angles), radial * np.sin(angles)))


def simulate_cells(nk_theta, lengths, seed: int, index: int, sequence_length: int):
    """Return the full path of every NK cell, and the target positions."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, index]))
    targets = _uniform_in_disk(rng, len(lengths))
    starts = _uniform_in_disk(rng, len(nk_theta))
    sources = [
        {"x": float(x), "y": float(y), "L": float(length)}
        for (x, y), length in zip(targets, lengths, strict=True)
    ]
    paths = []
    for (kappa, d_tau, speed), (x, y) in zip(np.asarray(nk_theta, float), starts, strict=True):
        config = {
            "field_type": "cancer",
            "target_L_mode": "physical_length",
            "turn_bias_mode": "wrapped",
            "target_Q": 0.01,
            "targets": sources,
            "T_max": float(sequence_length - 1),
            "lambda_": 1.0,
            "s": float(speed),
            "initial_x": float(x),
            "initial_y": float(y),
            "theta_init": float(rng.uniform(0.0, 2.0 * np.pi)),
        }
        paths.append(simulate_codling_walk({"kappa": kappa, "d_tau": d_tau}, config, rng))
    return paths, targets


def record(path, sequence_length: int) -> np.ndarray:
    times = np.arange(sequence_length, dtype=float)
    return np.column_stack([np.interp(times, path.t, axis) for axis in (path.x, path.y)])


def draw_parameters(scenes: int, seed: int, nk_counts, target_counts) -> dict[str, np.ndarray]:
    """Parameters from the prior, padded with zeros; the counts are cycled and shuffled."""
    rng = np.random.default_rng(seed)
    grid = np.array([(m, n) for m in nk_counts for n in target_counts])
    counts = rng.permutation(grid[np.arange(scenes) % len(grid)])
    nk_mask = np.arange(MAX_NK) < counts[:, :1]
    target_mask = np.arange(MAX_TARGETS) < counts[:, 1:]
    nk_theta = rng.uniform(NK_LOW, NK_HIGH, (scenes, MAX_NK, 3)) * nk_mask[..., None]
    lengths = rng.uniform(LENGTH_LOW, LENGTH_HIGH, (scenes, MAX_TARGETS)) * target_mask
    return {
        "nk_theta": nk_theta,
        "lengths": lengths,
        "nk_mask": nk_mask,
        "target_mask": target_mask,
    }


def _record_scene(
    index, nk_theta, lengths, nk_mask, target_mask, seed, sequence_length, position_noise
):
    paths, targets = simulate_cells(
        nk_theta[nk_mask], lengths[target_mask], seed, index, sequence_length
    )
    tracks = np.zeros((MAX_NK, sequence_length, 2), dtype=np.float32)
    clean = np.zeros((MAX_NK, sequence_length, 2))
    for row, path in enumerate(paths):
        clean[row] = record(path, sequence_length)
    if position_noise:
        # One block of draws for all rows, so that a cell's noise does not depend on the others.
        sd = position_noise * nk_theta[nk_mask][:, 2]
        clean[: len(paths)] += (
            sd[:, None, None] * _noise(index, seed, sequence_length)[: len(paths)]
        )
    tracks[: len(paths)] = clean[: len(paths)]
    padded = np.zeros((MAX_TARGETS, 2), dtype=np.float32)
    padded[: len(targets)] = targets
    return tracks, padded


def _noise(index: int, seed: int, sequence_length: int) -> np.ndarray:
    """Standard Gaussian noise of the NK tracks (MAX_NK, time, 2) of scene ``index``."""
    return add_position_noise(np.zeros((MAX_NK, sequence_length, 2)), 1.0, seed, index)


def simulate_cell_dataset(
    scenes: int,
    seed: int,
    *,
    sequence_length: int,
    nk_counts=ALL_NK_COUNTS,
    target_counts=ALL_TARGET_COUNTS,
    workers: int = 1,
    position_noise: float = 0.0,
) -> dict[str, np.ndarray]:
    """Tracks (scenes, MAX_NK, time, 2), targets, masks and parameters of simulated scenes.

    ``position_noise`` is the standard deviation of the noise on every recorded coordinate, relative
    to the speed of its NK cell.
    """
    if not np.isfinite(position_noise) or position_noise < 0:
        raise ValueError("position_noise must be finite and nonnegative")
    data = draw_parameters(scenes, seed, nk_counts, target_counts)
    arguments = (
        range(scenes),
        data["nk_theta"],
        data["lengths"],
        data["nk_mask"],
        data["target_mask"],
        repeat(seed),
        repeat(sequence_length),
        repeat(position_noise),
    )
    if workers == 1:
        rows = list(map(_record_scene, *arguments))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(_record_scene, *arguments, chunksize=64))
    data["tracks"] = np.stack([row[0] for row in rows])
    data["targets"] = np.stack([row[1] for row in rows])
    return data
