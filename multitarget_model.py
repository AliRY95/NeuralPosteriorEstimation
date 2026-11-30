"""Shared observation encoding and simulations for the multi-target posterior."""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat

import numpy as np
from scipy.special import kv

from simulator_trajectory import simulate_codling_walk

SEQUENCE_LENGTH = 50
MAX_TARGETS = 5
SUMMARY_REFERENCE_LENGTHS = (2.0, 8.0, 25.0, 70.0)
SUMMARY_INPUT_LENGTH = 57
RAW_SCHEMA = "nk_relative_50_x_y_time_then_5_sorted_target_x_y_mask"
# Third entry of the seed sequence of the position noise, so that it never meets a walk's stream.
NOISE_STREAM = 2**31 - 1
SUMMARY_SCHEMA = "multitarget_summary_v1"


def _validate_scene(
    times: np.ndarray,
    positions: np.ndarray,
    targets: np.ndarray,
    radius: float | None,
    sequence_length: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if sequence_length < 2:
        raise ValueError("sequence_length must be at least 2")
    times = np.asarray(times, dtype=float)
    positions = np.asarray(positions, dtype=float)
    targets = np.asarray(targets, dtype=float)
    if times.ndim != 1 or len(times) < 2 or positions.shape != (len(times), 2):
        raise ValueError("at least two times and one (x, y) position per time are required")
    if targets.ndim != 2 or targets.shape[1] != 2 or not 1 <= len(targets) <= MAX_TARGETS:
        raise ValueError(f"target coordinates must have shape (n, 2), with 1 <= n <= {MAX_TARGETS}")
    if not all(np.isfinite(a).all() for a in (times, positions, targets)):
        raise ValueError("times and coordinates must be finite")
    if np.any(np.diff(times) <= 0):
        raise ValueError("trajectory times must be strictly increasing")
    if radius is not None:
        if not np.isfinite(radius) or radius <= 0:
            raise ValueError("training radius must be finite and positive")
        distances = np.linalg.norm(targets - positions[0], axis=1)
        if np.any(distances > radius + 1e-6):
            raise ValueError(f"all targets must be within the training radius of {radius:g}")
    return times, positions, targets


def raw_input_length(sequence_length: int = SEQUENCE_LENGTH) -> int:
    if sequence_length < 2:
        raise ValueError("sequence_length must be at least 2")
    return sequence_length * 3 + MAX_TARGETS * 3


def _wrap_angle(angle: np.ndarray) -> np.ndarray:
    return np.arctan2(np.sin(angle), np.cos(angle))


def _field_direction(positions: np.ndarray, targets: np.ndarray, length_scale: float) -> np.ndarray:
    """Return the normalized multi-target cancer gradient direction at each position."""
    sqrt_p = 1.0 / length_scale
    diff = positions[:, None, :] - targets[None, :, :]
    r = np.linalg.norm(diff, axis=-1)
    safe_r = np.maximum(r, 1e-6)
    arg = np.minimum(sqrt_p * safe_r, 500.0)
    mag = sqrt_p * kv(1, arg) / safe_r
    mag = np.where(r < 1e-6, 0.0, mag)
    grad = np.sum(-mag[:, :, None] * diff, axis=1)
    return np.arctan2(grad[:, 1], grad[:, 0])


def encode_observation(
    times: np.ndarray,
    positions: np.ndarray,
    targets: np.ndarray,
    *,
    radius: float | None = None,
    sequence_length: int = SEQUENCE_LENGTH,
) -> np.ndarray:
    """Encode an NK trajectory and stationary target coordinates in one frame."""
    times, positions, targets = _validate_scene(times, positions, targets, radius, sequence_length)

    relative_positions = positions - positions[0]
    relative_targets = targets - positions[0]
    distances = np.linalg.norm(relative_targets, axis=1)
    order = np.lexsort((relative_targets[:, 1], relative_targets[:, 0], distances))
    target_features = np.zeros((MAX_TARGETS, 3), dtype=np.float32)
    target_features[: len(targets), :2] = relative_targets[order]
    target_features[: len(targets), 2] = 1.0
    normalized_time = (times - times[0]) / (times[-1] - times[0])
    model_time = np.linspace(0.0, 1.0, sequence_length)
    trajectory = np.column_stack(
        (
            np.interp(model_time, normalized_time, relative_positions[:, 0]),
            np.interp(model_time, normalized_time, relative_positions[:, 1]),
            model_time,
        )
    ).astype(np.float32)
    return np.concatenate((trajectory.ravel(), target_features.ravel()))


def encode_summary(
    times: np.ndarray,
    positions: np.ndarray,
    targets: np.ndarray,
    *,
    radius: float | None = None,
    sequence_length: int = SEQUENCE_LENGTH,
) -> np.ndarray:
    """Encode rotation-, translation-, and target-order-invariant trajectory summaries."""
    times, positions, targets = _validate_scene(times, positions, targets, radius, sequence_length)

    normalized_time = (times - times[0]) / (times[-1] - times[0])
    model_time = np.linspace(0.0, 1.0, sequence_length)
    pos = np.column_stack(
        (
            np.interp(model_time, normalized_time, positions[:, 0]),
            np.interp(model_time, normalized_time, positions[:, 1]),
        )
    )
    disp = np.diff(pos, axis=0)
    step_len = np.linalg.norm(disp, axis=1)
    valid = step_len > 1e-8
    headings = np.arctan2(disp[:, 1], disp[:, 0])
    pair_valid = valid[:-1] & valid[1:]
    dphi = _wrap_angle(headings[1:] - headings[:-1])

    q_speed = np.quantile(step_len, [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 1.0])
    mean_speed = float(np.mean(step_len))
    std_speed = float(np.std(step_len))
    cv_speed = std_speed / max(mean_speed, 1e-8)

    if pair_valid.any():
        dv = dphi[pair_valid]
        w = np.minimum(step_len[:-1], step_len[1:])[pair_valid]
        w_sum = max(float(np.sum(w)), 1e-8)
        cos_dphi = np.cos(dv)
        mean_cos = float(np.mean(cos_dphi))
        w_mean_cos = float(np.sum(w * cos_dphi) / w_sum)
        std_cos = float(np.std(cos_dphi))
        mean_cos2 = float(np.mean(np.cos(2.0 * dv)))
        abs_dphi = np.abs(dv)
        q_abs = np.quantile(abs_dphi, [0.1, 0.25, 0.5, 0.75, 0.9])
        frac_straight = float(np.mean(abs_dphi < 0.25))
        frac_sharp = float(np.mean(abs_dphi > 1.0))
        fast = pair_valid & (np.minimum(step_len[:-1], step_len[1:]) >= 0.85 * q_speed[5])
        fast_mean_cos = float(np.mean(np.cos(dphi[fast]))) if fast.any() else mean_cos
        fast_std_abs = float(np.std(np.abs(dphi[fast]))) if fast.any() else float(np.std(abs_dphi))
    else:
        mean_cos, w_mean_cos, std_cos, mean_cos2 = 1.0, 1.0, 0.0, 1.0
        q_abs = np.zeros(5)
        frac_straight, frac_sharp = 1.0, 0.0
        fast_mean_cos, fast_std_abs = 1.0, 0.0

    pair2_valid = valid[:-2] & valid[2:]
    mean_cos_lag2 = (
        float(np.mean(np.cos(_wrap_angle(headings[2:][pair2_valid] - headings[:-2][pair2_valid]))))
        if pair2_valid.any()
        else 1.0
    )
    pair3_valid = valid[:-3] & valid[3:]
    mean_cos_lag3 = (
        float(np.mean(np.cos(_wrap_angle(headings[3:][pair3_valid] - headings[:-3][pair3_valid]))))
        if pair3_valid.any()
        else 1.0
    )

    total_path = float(np.sum(step_len))
    net_disp = float(np.linalg.norm(pos[-1] - pos[0]))
    tortuosity = net_disp / max(total_path, 1e-8)

    diff_all = pos[:, None, :] - targets[None, :, :]
    dist_all = np.linalg.norm(diff_all, axis=-1)
    min_dist_t = np.min(dist_all, axis=1)
    init_dists = np.sort(dist_all[0])
    d1 = float(init_dists[0])
    d2 = float(init_dists[1]) if len(init_dists) > 1 else 120.0
    n_targets = float(len(targets))
    min_d_ever = float(np.min(min_dist_t))
    max_d_ever = float(np.max(min_dist_t))
    final_d = float(min_dist_t[-1])
    delta_d_nearest = float(min_dist_t[-1] - min_dist_t[0])
    radial_progress_frac = float(np.mean(np.diff(min_dist_t) < 0))

    half = (len(headings) + 1) // 2
    chem_feats: list[float] = []
    for length_ref in SUMMARY_REFERENCE_LENGTHS:
        pref_step = _field_direction(pos[:-1], targets, length_ref)
        align_step = _wrap_angle(headings - pref_step)
        cos_align = float(np.mean(np.cos(align_step[valid]))) if valid.any() else 0.0
        cos_align_end = (
            float(np.mean(np.cos(align_step[half:][valid[half:]])))
            if valid[half:].any()
            else cos_align
        )

        pref_turn = _field_direction(pos[1:-1], targets, length_ref)
        align_turn = _wrap_angle(headings[:-1] - pref_turn)
        if pair_valid.any():
            a = align_turn[pair_valid]
            dv = dphi[pair_valid]
            denom = float(np.mean(a * a)) + 1e-6
            slope = float(-np.mean(dv * a) / denom)
            if np.std(a) > 1e-6 and np.std(dv) > 1e-6:
                corr = float(np.corrcoef(dv, -a)[0, 1])
            else:
                corr = 0.0
            cos_gain = float(
                np.mean(
                    np.cos(_wrap_angle(headings[1:][pair_valid] - pref_turn[pair_valid]))
                    - np.cos(a)
                )
            )
        else:
            slope, corr, cos_gain = 0.0, 0.0, 0.0
        chem_feats.extend([cos_align, cos_align_end, slope, corr, cos_gain])

    summary = np.array(
        [
            mean_cos,
            w_mean_cos,
            std_cos,
            mean_cos2,
            mean_cos_lag2,
            mean_cos_lag3,
            frac_straight,
            frac_sharp,
            fast_mean_cos,
            fast_std_abs,
            *q_abs,
            mean_speed,
            std_speed,
            cv_speed,
            *q_speed,
            total_path,
            net_disp,
            tortuosity,
            n_targets,
            d1,
            d2,
            min_d_ever,
            max_d_ever,
            final_d,
            delta_d_nearest,
            radial_progress_frac,
            *chem_feats,
        ],
        dtype=np.float32,
    )
    if summary.shape != (SUMMARY_INPUT_LENGTH,) or not np.isfinite(summary).all():
        raise RuntimeError("Summary statistics produced invalid values")
    return summary


def simulate_scene(
    params,
    count: int,
    seed: int,
    index: int,
    *,
    radius: float,
    target_L_mode: str,
    turn_bias_mode: str,
    sequence_length: int = SEQUENCE_LENGTH,
    walk: int | None = None,
    slow_down_radius: float | None = None,
):
    """Simulate scene number ``index``: return its full path and target positions.

    ``seed`` and ``index`` determine the targets and the walk. A ``walk`` number keeps the targets
    but draws an independent walk among them. ``slow_down_radius`` overrides the simulator's.
    """
    rng = np.random.default_rng(np.random.SeedSequence([seed, index]))
    radial = radius * np.sqrt(rng.uniform(size=int(count)))
    angles = rng.uniform(0.0, 2.0 * np.pi, size=int(count))
    targets = np.column_stack((radial * np.cos(angles), radial * np.sin(angles)))
    if walk is not None:
        rng = np.random.default_rng(np.random.SeedSequence([seed, index, 1 + walk]))
    config = {
        "field_type": "cancer",
        "target_L_mode": target_L_mode,
        "turn_bias_mode": turn_bias_mode,
        "target_Q": 0.01,
        "targets": [{"x": x, "y": y} for x, y in targets],
        "T_max": float(sequence_length - 1),
        "lambda_": 1.0,
        "s": float(params[3]),
        "theta_init": float(rng.uniform(0.0, 2.0 * np.pi)),
    }
    if slow_down_radius is not None:
        config["slow_down_radius"] = slow_down_radius
    theta = {"kappa": float(params[0]), "d_tau": float(params[1]), "target_L": float(params[2])}
    return simulate_codling_walk(theta, config, rng), targets


def add_position_noise(positions: np.ndarray, sd: float, seed: int, index: int) -> np.ndarray:
    """Add independent Gaussian noise of standard deviation ``sd`` to every recorded coordinate.

    The draws depend only on ``seed`` and ``index``: the walk is the same at every noise level, and
    the noise is the same up to its size.
    """
    rng = np.random.default_rng(np.random.SeedSequence([seed, index, NOISE_STREAM]))
    return positions + sd * rng.normal(size=positions.shape)


def _simulate_chunk(
    start: int,
    theta: np.ndarray,
    counts: np.ndarray,
    seed: int,
    radius: float,
    target_L_mode: str,
    turn_bias_mode: str,
    feature_mode: str,
    sequence_length: int,
    position_noise: float,
) -> tuple[int, np.ndarray]:
    encoder = encode_summary if feature_mode == "summary" else encode_observation
    width = SUMMARY_INPUT_LENGTH if feature_mode == "summary" else raw_input_length(sequence_length)
    result = np.empty((len(theta), width), dtype=np.float32)
    times = np.arange(sequence_length, dtype=float)
    for offset, (params, count) in enumerate(zip(theta, counts, strict=True)):
        trajectory, targets = simulate_scene(
            params,
            count,
            seed,
            start + offset,
            radius=radius,
            target_L_mode=target_L_mode,
            turn_bias_mode=turn_bias_mode,
            sequence_length=sequence_length,
        )
        positions = np.column_stack(
            (
                np.interp(times, trajectory.t, trajectory.x),
                np.interp(times, trajectory.t, trajectory.y),
            )
        )
        if position_noise:
            sd = position_noise * float(params[3])
            positions = add_position_noise(positions, sd, seed, start + offset)
        # With noise a target at the edge can be slightly further away than the placement radius.
        result[offset] = encoder(
            times,
            positions,
            targets,
            radius=None if position_noise else radius,
            sequence_length=sequence_length,
        )
    return start, result


def simulate_dataset(
    theta: np.ndarray,
    counts: Sequence[int] | np.ndarray,
    *,
    radius: float,
    seed: int,
    workers: int = 1,
    chunk_size: int = 250,
    target_L_mode: str = "direct",
    turn_bias_mode: str = "legacy",
    feature_mode: str = "raw",
    sequence_length: int = SEQUENCE_LENGTH,
    position_noise: float = 0.0,
) -> np.ndarray:
    """Simulate indexed samples reproducibly, independent of worker count.

    ``position_noise`` is the standard deviation of the noise on every recorded coordinate, relative
    to the speed ``s`` (the distance covered in one time unit). 0.01 is 1% of a step.
    """
    theta = np.asarray(theta, dtype=np.float32)
    counts_array = np.asarray(counts)
    if (
        theta.ndim != 2
        or theta.shape[1] != 4
        or counts_array.ndim != 1
        or len(theta) != len(counts_array)
    ):
        raise ValueError("theta must be (n, 4), with one target count per simulation")
    if not len(theta) or not np.isfinite(theta).all():
        raise ValueError("theta must be nonempty and finite")
    if (
        not np.isfinite(counts_array).all()
        or np.any(counts_array != counts_array.astype(int))
        or np.any((counts_array < 1) | (counts_array > MAX_TARGETS))
    ):
        raise ValueError("target counts must be integers from 1 to 5")
    if not np.isfinite(radius) or radius <= 0 or workers < 1 or chunk_size < 1 or seed < 0:
        raise ValueError("radius, worker count and chunk size must be positive; seed nonnegative")
    if sequence_length < 2:
        raise ValueError("sequence_length must be at least 2")
    if not np.isfinite(position_noise) or position_noise < 0:
        raise ValueError("position_noise must be finite and nonnegative")
    if target_L_mode not in ("legacy", "direct", "physical_length"):
        raise ValueError("unknown target_L_mode")
    if turn_bias_mode not in ("legacy", "wrapped"):
        raise ValueError("unknown turn_bias_mode")
    if feature_mode not in ("raw", "summary"):
        raise ValueError("feature_mode must be 'raw' or 'summary'")
    width = SUMMARY_INPUT_LENGTH if feature_mode == "summary" else raw_input_length(sequence_length)
    output = np.empty((len(theta), width), dtype=np.float32)
    starts = list(range(0, len(theta), chunk_size))
    arguments = (
        (
            start,
            theta[start : start + chunk_size],
            counts_array[start : start + chunk_size],
            seed,
            radius,
            target_L_mode,
            turn_bias_mode,
            feature_mode,
            sequence_length,
            position_noise,
        )
        for start in starts
    )
    if workers == 1:
        chunks = (_simulate_chunk(*args) for args in arguments)
        for start, data in chunks:
            output[start : start + len(data)] = data
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            chunks = pool.map(
                _simulate_chunk,
                starts,
                (theta[start : start + chunk_size] for start in starts),
                (counts_array[start : start + chunk_size] for start in starts),
                repeat(seed),
                repeat(radius),
                repeat(target_L_mode),
                repeat(turn_bias_mode),
                repeat(feature_mode),
                repeat(sequence_length),
                repeat(position_noise),
            )
            for start, data in chunks:
                output[start : start + len(data)] = data
    return output
