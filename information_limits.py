"""How accurately the walk parameters can be inferred at best.

``exact_posterior`` treats every turn of the path as observed. The networks' inputs (positions at
integer times, or summaries of them) are functions of that path and the targets. Its mean is the
best possible estimate from the turns, and its average error is the floor to compare networks with.

How strict the floor is depends on the parameter, because the speed along the path also depends on
``target_L``, through the slow-down near targets (``SLOW_DOWN_RADIUS``).

- For kappa and d_tau the floor is strict. Given the positions, the speed depends on s and L and not
  on them, so a network can gain at most what knowing L would give (``exact_known_L``): under 1%.
- For target_L it is the floor of the *turns* only. The slow-down is a factor of 0.9999 at one decay
  length, but noise-free positions show it, and they then determine L almost exactly, even with one
  target. ``python information_limits.py speed`` measures how much speed information survives
  measurement noise, and how much there would be if the slow-down were stronger.

The other part of this module is a lower bound:

``cramer_rao_rmse``
    A Cramér-Rao lower bound on the floor of kappa and d_tau. It holds for posterior means under a
    uniform prior, unlike the textbook bound for unbiased estimators. See
    ``manuscript/methodology.tex``. For target_L there is nothing to compute: with one target the
    turns carry no information, so the bound is the prior SD, and with three or more the information
    diverges near the points where the gradients cancel, so there is no bound.

The first turn of a walk is left out because the initial heading is uniform and unobserved.

    python information_limits.py            # writes data/information_limits.json
    python information_limits.py speed      # writes data/speed_information.json
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path

import numpy as np
from scipy.linalg import solveh_banded
from scipy.special import i0e, i1e, k1, k1e, logsumexp
from scipy.stats import qmc

from multitarget_model import MAX_TARGETS, SEQUENCE_LENGTH, simulate_scene
from simulator_trajectory import SLOW_DOWN_RADIUS
from train_multitarget_model import HIGH, LOW

NAMES = ("kappa", "d_tau", "target_L")
GRID = 60
TURN_RATE = 1.0
SCENE = {"radius": 80.0, "target_L_mode": "physical_length", "turn_bias_mode": "wrapped"}

# The speed analysis: relative error of a measured speed, and radii at which a walker stops.
SPEED_NOISE = (0.0, 1e-6, 1e-5, 1e-4, 1e-3, 0.01, 0.05, 0.1)
SPEED_RADII = (SLOW_DOWN_RADIUS, 0.01, 0.03, 0.1, 0.3)
SPEED_GRID = np.linspace(LOW[2], HIGH[2], 801)


################################################################################
# Observable turns of a path
################################################################################
def observable_turns(path, targets: np.ndarray):
    """Turn angles, headings before each turn, and the target offsets where each turn happens."""
    position = np.column_stack((path.x, path.y))
    heading = path.segment_angles
    moved = np.any(np.diff(position, axis=0) != 0.0, axis=1)
    keep = np.flatnonzero(moved[1:] & moved[:-1]) + 1  # segment k turns at position k
    offset = targets[None, :, :] - position[keep][:, None, :]
    return heading[keep] - heading[keep - 1], heading[keep - 1], offset


def preferred_direction(offset: np.ndarray, lengths: np.ndarray):
    """Direction of the summed gradient for each candidate decay length: (turns, len(lengths)).

    ``offset`` is (turns, targets, 2). The common factor exp(-nearest / L) is dropped, which does
    not change the direction.
    """
    distance = np.linalg.norm(offset, axis=-1)
    unit = offset / distance[..., None]
    z = distance[..., None] / lengths
    scale = np.exp(z.min(axis=1, keepdims=True) - z)
    weight = k1e(z) * scale
    vector = np.einsum("ktl,ktc->klc", weight, unit)
    return np.arctan2(vector[..., 1], vector[..., 0])


def wrap(angle: np.ndarray) -> np.ndarray:
    return np.arctan2(np.sin(angle), np.cos(angle))


################################################################################
# Exact posterior
################################################################################
def grid_axis(low: float, high: float, size: int = GRID) -> tuple[np.ndarray, np.ndarray]:
    """Cell edges and midpoints of a uniform prior on [low, high]."""
    edges = np.linspace(float(low), float(high), size + 1)
    return edges, 0.5 * (edges[1:] + edges[:-1])


def _normalise(log_density: np.ndarray) -> np.ndarray:
    density = np.exp(log_density - log_density.max())
    return density / density.sum()


def _summarise(marginal: np.ndarray, edges: np.ndarray, middle: np.ndarray, truth: float):
    cdf = np.concatenate(([0.0], np.cumsum(marginal)))
    low, high = np.interp([0.05, 0.95], cdf / cdf[-1], edges)
    return float(marginal @ middle), bool(low <= truth <= high)


def turn_log_density(path, targets: np.ndarray, kappa, d_tau, lengths):
    """Log likelihood of the turns on the grid (kappa, d_tau, lengths), and their number."""
    turn, heading, offset = observable_turns(path, targets)
    bearing = wrap(heading[:, None] - preferred_direction(offset, lengths))
    # sum over turns of cos(turn - mu) with mu = -d_tau * bearing, for every (d_tau, L)
    cosines = np.zeros((len(d_tau), bearing.shape[1]))
    for row, slope in enumerate(d_tau):
        cosines[row] = np.cos(turn[:, None] + slope * bearing).sum(axis=0)
    log_bessel = np.log(i0e(kappa)) + kappa
    log_density = kappa[:, None, None] * cosines[None] - (len(turn) * log_bessel)[:, None, None]
    return log_density, len(turn)


def exact_posterior(path, targets: np.ndarray, params) -> dict[str, np.ndarray]:
    """Posterior means and 90% interval membership, with ``target_L`` unknown and known."""
    kappa_edges, kappa = grid_axis(LOW[0], HIGH[0])
    d_edges, d_tau = grid_axis(LOW[1], HIGH[1])
    l_edges, lengths = grid_axis(LOW[2], HIGH[2])
    log_density, turns = turn_log_density(
        path, targets, kappa, d_tau, np.append(lengths, float(params[2]))
    )

    unknown = _normalise(log_density[..., :-1])
    known = _normalise(log_density[..., -1])
    rows = [
        _summarise(unknown.sum(axis=(1, 2)), kappa_edges, kappa, float(params[0])),
        _summarise(unknown.sum(axis=(0, 2)), d_edges, d_tau, float(params[1])),
        _summarise(unknown.sum(axis=(0, 1)), l_edges, lengths, float(params[2])),
    ]
    rows_known = [
        _summarise(known.sum(axis=1), kappa_edges, kappa, float(params[0])),
        _summarise(known.sum(axis=0), d_edges, d_tau, float(params[1])),
    ]
    return {
        "mean": np.array([row[0] for row in rows]),
        "covered": np.array([row[1] for row in rows]),
        "mean_known_L": np.array([row[0] for row in rows_known]),
        "covered_known_L": np.array([row[1] for row in rows_known]),
        "turns": np.array(turns),
    }


def _exact_scene(index, params, count, seed, sequence_length):
    path, targets = simulate_scene(
        params, count, seed, index, sequence_length=sequence_length, **SCENE
    )
    return exact_posterior(path, targets, params)


def exact_posteriors(
    theta: np.ndarray,
    count: int,
    seed: int,
    *,
    sequence_length: int = SEQUENCE_LENGTH,
    workers: int = 1,
) -> dict[str, np.ndarray]:
    """Exact posteriors for the scenes that ``simulate_dataset`` makes from the same seed."""
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(
            pool.map(
                _exact_scene,
                range(len(theta)),
                theta,
                repeat(count),
                repeat(seed),
                repeat(sequence_length),
                chunksize=10,
            )
        )
    return {key: np.stack([row[key] for row in rows]) for key in rows[0]}


################################################################################
# Exact posterior for scenes of several cells
################################################################################
def _cell_evidence(path, targets, columns, lengths, kappa, d_tau):
    """For every candidate set of lengths: log evidence of one track and its kappa, d_tau marginals.

    ``columns`` is (candidates, targets), indices into the grid ``lengths``.
    """
    turn, heading, offset = observable_turns(path, targets)
    distance = np.linalg.norm(offset, axis=-1)
    unit = offset / distance[..., None]
    weight = k1(distance[..., None] / lengths) / lengths  # (turns, targets, lengths)
    vector = np.zeros((2, len(turn), len(columns)))
    for target in range(targets.shape[0]):
        part = weight[:, target, columns[:, target]]
        vector += part * unit[:, target].T[:, :, None]
    bearing = wrap(heading[:, None] - np.arctan2(vector[1], vector[0]))
    # cos(turn + d_tau * bearing), one d_tau after the other by rotating in the complex plane
    phase = np.exp(1j * (turn[:, None] + d_tau[0] * bearing))
    rotation = np.exp(1j * (d_tau[1] - d_tau[0]) * bearing)
    cosines = np.empty((len(d_tau), len(columns)))
    for row in range(len(d_tau)):
        cosines[row] = phase.real.sum(axis=0)
        phase *= rotation
    log_bessel = np.log(i0e(kappa)) + kappa
    log_density = kappa[:, None, None] * cosines[None] - (len(turn) * log_bessel)[:, None, None]
    top = log_density.max(axis=(0, 1))
    density = np.exp(log_density - top)
    total = density.sum(axis=(0, 1))
    return top + np.log(total), density.sum(axis=1) / total, density.sum(axis=0) / total


def _length_summary(weights, columns, edges, middle, truth):
    marginals = [np.bincount(column, weights, minlength=len(middle)) for column in columns.T]
    rows = [_summarise(m, edges, middle, value) for m, value in zip(marginals, truth, strict=True)]
    return np.array([row[0] for row in rows]), np.array([row[1] for row in rows])


def exact_cell_posterior(paths, targets, nk_theta, lengths, *, candidates=4096, grid=40, seed=0):
    """Posterior of every cell's parameters given every turn of every NK cell in the scene.

    The joint prior of the targets' lengths is sampled with a Sobol sequence. For each candidate the
    evidence of each track, with its kappa and d_tau integrated out on a grid, is exact, and the
    product over tracks weights the candidate. Also returns the result for the first track alone.
    """
    kappa_edges, kappa = grid_axis(LOW[0], HIGH[0], grid)
    d_edges, d_tau = grid_axis(LOW[1], HIGH[1], grid)
    l_edges, middle = grid_axis(LOW[2], HIGH[2], grid)
    sobol = qmc.Sobol(len(lengths), seed=seed).random(candidates)
    columns = np.minimum((sobol * grid).astype(int), grid - 1)
    cells = [_cell_evidence(p, targets, columns, middle, kappa, d_tau) for p in paths]
    weights = _normalise(np.sum([cell[0] for cell in cells], axis=0))
    alone = _normalise(cells[0][0])
    nk_mean, nk_covered = np.empty((len(paths), 2)), np.empty((len(paths), 2), dtype=bool)
    for row, (_, of_kappa, of_d) in enumerate(cells):
        nk_mean[row, 0], nk_covered[row, 0] = _summarise(
            of_kappa @ weights, kappa_edges, kappa, float(nk_theta[row][0])
        )
        nk_mean[row, 1], nk_covered[row, 1] = _summarise(
            of_d @ weights, d_edges, d_tau, float(nk_theta[row][1])
        )
    length_mean, length_covered = _length_summary(weights, columns, l_edges, middle, lengths)
    single_mean, _ = _length_summary(alone, columns, l_edges, middle, lengths)
    return {
        "nk_mean": nk_mean,
        "nk_covered": nk_covered,
        "length_mean": length_mean,
        "length_covered": length_covered,
        "length_mean_one_cell": single_mean,
        "effective_candidates": float(1.0 / np.sum(weights**2)),
    }


################################################################################
# What the speed along the path says about target_L
################################################################################
def log_speed_factor(position, targets, lengths, radius=SLOW_DOWN_RADIUS) -> np.ndarray:
    """Log of the simulator's speed factor at each position, for each length: (positions, lengths).

    Minus infinity where the walker would stand still.
    """
    offset = targets[None, :, :] - position[:, None, :]
    distance = np.linalg.norm(offset, axis=-1)
    unit = offset / distance[..., None]
    vector = np.einsum("ktl,ktc->klc", k1(distance[..., None] / lengths), unit)
    ratio = np.linalg.norm(vector, axis=-1) / k1(radius)
    return np.where(ratio > 1.0, -np.inf, -ratio)


def speed_log_likelihood(log_speed, log_factor, noise: float) -> np.ndarray:
    """Log likelihood of every length, given the log speed of the segments with relative ``noise``.

    The speed s is unknown and integrated out (flat in log s).
    """
    possible = np.isfinite(log_factor).all(axis=0)
    result = np.full(log_factor.shape[1], -np.inf)
    residual = log_speed[:, None] - log_factor[:, possible]
    residual = residual - residual.mean(axis=0)
    result[possible] = -0.5 * np.square(residual).sum(axis=0) / noise**2
    return result


def _posterior_mean(log_likelihood: np.ndarray, grid: np.ndarray) -> float:
    if not np.isfinite(log_likelihood).any():
        return float(grid.mean())
    weight = _normalise(np.where(np.isfinite(log_likelihood), log_likelihood, -np.inf))
    return float(weight @ grid)


def length_estimates(params, count, seed, index, radius, noises=SPEED_NOISE, grid=SPEED_GRID):
    """Posterior means of target_L from the turns, the speeds and both, for each noise level.

    None if the walker never moved. Zero noise is replaced by 1e-9, finer than the grid can resolve.
    """
    path, targets = simulate_scene(params, count, seed, index, slow_down_radius=radius, **SCENE)
    position = np.column_stack((path.x, path.y))
    distance, duration = np.linalg.norm(np.diff(position, axis=0), axis=1), np.diff(path.t)
    moving = (distance > 0) & (duration > 0)
    if moving.sum() < 2:
        return None
    log_speed = np.log(distance[moving] / duration[moving])
    factor = log_speed_factor(position[:-1][moving], targets, grid, radius)
    kappa, d_tau = grid_axis(LOW[0], HIGH[0], 30)[1], grid_axis(LOW[1], HIGH[1], 30)[1]
    turns = logsumexp(turn_log_density(path, targets, kappa, d_tau, grid)[0], axis=(0, 1))
    error = np.random.default_rng([seed, index, 7]).normal(size=len(log_speed))
    estimates = {"turns": _posterior_mean(turns, grid)}
    for noise in noises:
        sigma = max(noise, 1e-9)
        speed = speed_log_likelihood(log_speed + sigma * error, factor, sigma)
        estimates[f"speed {noise:g}"] = _posterior_mean(speed, grid)
        estimates[f"both {noise:g}"] = _posterior_mean(speed + turns, grid)
    return estimates


def _rmse_spread(error: np.ndarray) -> float:
    """Standard error of an RMSE (delta method)."""
    square = error**2
    rmse = np.sqrt(square.mean())
    return float(square.std() / np.sqrt(len(square)) / (2 * rmse)) if rmse > 0 else 0.0


def _length_row(index, params, count, seed, radius):
    return length_estimates(params, count, seed, index, radius)


def speed_information(scenes: int, seed: int, workers: int) -> dict:
    """RMSE of target_L for every slow-down radius, noise level and number of targets."""
    report: dict = {"noise": list(SPEED_NOISE), "scenes": scenes, "radii": {}}
    groups = {"1 target": (1,), "2-5 targets": (2, 3, 4, 5)}
    for radius in SPEED_RADII:
        entry: dict = {}
        for group, counts in groups.items():
            rows, truths = [], []
            for count in counts:
                number = scenes // len(counts)
                theta = np.random.default_rng([seed, count]).uniform(LOW, HIGH, (number, 4))
                with ProcessPoolExecutor(max_workers=workers) as pool:
                    results = list(
                        pool.map(
                            _length_row,
                            range(number),
                            theta,
                            repeat(count),
                            repeat(seed + count),
                            repeat(radius),
                            chunksize=10,
                        )
                    )
                for row, params in zip(results, theta, strict=True):
                    if row is not None:
                        rows.append(row)
                        truths.append(params[2])
            error = {key: np.array([row[key] for row in rows]) - truths for key in rows[0]}
            prior = np.mean([LOW[2], HIGH[2]]) - np.array(truths)
            entry[group] = {
                "scenes": len(rows),
                "frozen": number * len(counts) - len(rows),
                "prior_mean_guess": float(np.sqrt(np.mean(prior**2))),
                "rmse": {k: float(np.sqrt(np.mean(v**2))) for k, v in error.items()},
                "standard_error": {k: _rmse_spread(v) for k, v in error.items()},
            }
            print(f"radius {radius:g}, {group}: {json.dumps(entry[group])}", flush=True)
        report["radii"][f"{radius:g}"] = entry
    return report


################################################################################
# Cramér-Rao bound for a uniform prior
################################################################################
def cramer_rao_rmse(information, low: float, high: float, cells: int = 2000) -> float:
    """Lower bound on the RMSE of any estimator of a parameter that is uniform on [low, high].

    ``information`` is the Fisher information as a function of the parameter. For every weight q
    that vanishes at both ends, E[(estimate - theta)^2] >= E[q]^2 / (E[q^2 I] + E[q'^2]). The best
    weight solves -q'' + I q = 1, and the bound is then the mean of q. Without information this is
    the prior variance, and with constant information I it is (1 - tanh(u) / u) / I, where
    u = (high - low) sqrt(I) / 2.
    """
    step = (high - low) / cells
    inner = low + step * np.arange(1, cells)
    bands = np.empty((2, cells - 1))
    bands[0] = -1.0 / step**2
    bands[1] = 2.0 / step**2 + information(inner)
    weight = solveh_banded(bands, np.ones(cells - 1))
    return float(np.sqrt(weight.sum() * step / (high - low)))


def turn_information(kappa):
    """Fisher information of one turn about kappa, and about the mean turn angle."""
    ratio = i1e(kappa) / i0e(kappa)
    return 1.0 - ratio / kappa - ratio**2, kappa * ratio


def kappa_bound(sequence_length: int) -> float:
    """Every turn carries the same information about kappa, whatever the other parameters are."""
    turns = TURN_RATE * (sequence_length - 1)
    return cramer_rao_rmse(lambda k: turns * turn_information(k)[0], LOW[0], HIGH[0])


def _squared_bearings(args) -> tuple[int, int, float]:
    index, params, cells, count, seed, sequence_length = args
    path, targets = simulate_scene(
        params, count, seed, index, sequence_length=sequence_length, **SCENE
    )
    _, heading, offset = observable_turns(path, targets)
    direction = preferred_direction(offset, np.array([float(params[2])]))
    return *cells, float(np.sum(wrap(heading - direction[:, 0]) ** 2))


def d_tau_bound(
    count: int, sequence_length: int, *, seed: int, workers: int, cells: int = 10, walks: int = 60
) -> float:
    """Average over kappa of the bound on d_tau, with kappa, target_L and s known."""
    rng = np.random.default_rng(seed)
    kappa_edges, _ = grid_axis(LOW[0], HIGH[0], cells)
    d_edges, d_middle = grid_axis(LOW[1], HIGH[1], cells)
    rows, columns = np.repeat(np.indices((cells, cells)).reshape(2, -1), walks, axis=1)
    theta = rng.uniform(LOW, HIGH, (len(rows), 4))
    theta[:, 0] = rng.uniform(kappa_edges[rows], kappa_edges[rows + 1])
    theta[:, 1] = rng.uniform(d_edges[columns], d_edges[columns + 1])
    tasks = [
        (i, theta[i], (rows[i], columns[i]), count, seed, sequence_length) for i in range(len(rows))
    ]
    total = np.zeros((cells, cells))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for row, column, value in pool.map(_squared_bearings, tasks, chunksize=50):
            total[row, column] += value / walks
    _, kappa = grid_axis(LOW[0], HIGH[0], cells)
    bounds = [
        cramer_rao_rmse(
            lambda d, m=means, k=k: turn_information(k)[1] * np.interp(d, d_middle, m),
            LOW[1],
            HIGH[1],
        )
        for k, means in zip(kappa, total, strict=True)
    ]
    return float(np.sqrt(np.mean(np.square(bounds))))


################################################################################
# Report
################################################################################
def _errors(result: dict[str, np.ndarray], theta: np.ndarray) -> dict:
    block: dict = {"scenes": len(theta), "mean_turns": float(result["turns"].mean())}
    for suffix, names in (("", NAMES), ("_known_L", NAMES[:2])):
        error = result[f"mean{suffix}"] - theta[:, : len(names)]
        rmse = np.sqrt(np.mean(error**2, axis=0))
        spread = np.std(error**2, axis=0) / np.sqrt(len(error)) / (2 * rmse)
        covered = result[f"covered{suffix}"].mean(axis=0)
        block[f"exact{suffix}"] = {
            "rmse": dict(zip(names, rmse.tolist(), strict=True)),
            "standard_error": dict(zip(names, spread.tolist(), strict=True)),
            "coverage_90": dict(zip(names, covered.tolist(), strict=True)),
        }
    return block


def limits(sequence_length: int, scenes: int, seed: int, workers: int) -> dict:
    report: dict = {"by_target_count": {}}
    results, thetas = [], []
    for count in range(1, MAX_TARGETS + 1):
        block_seed = seed + count
        theta = np.random.default_rng(block_seed).uniform(LOW, HIGH, (scenes, 4))
        result = exact_posteriors(
            theta, count, block_seed, sequence_length=sequence_length, workers=workers
        )
        block = _errors(result, theta)
        block["cramer_rao_rmse"] = {
            "kappa": kappa_bound(sequence_length),
            "d_tau": d_tau_bound(count, sequence_length, seed=block_seed, workers=workers),
        }
        report["by_target_count"][str(count)] = block
        results.append(result)
        thetas.append(theta)
        print(f"{sequence_length} steps, {count} target(s): {json.dumps(block)}", flush=True)
    for name, chosen in (("multi_2_5", slice(1, None)), ("all", slice(None))):
        merged = {key: np.concatenate([r[key] for r in results[chosen]]) for key in results[0]}
        report[name] = _errors(merged, np.concatenate(thetas[chosen]))
        counts = [str(c) for c in range(1, MAX_TARGETS + 1)][chosen]
        report[name]["cramer_rao_rmse"] = {
            parameter: float(
                np.sqrt(
                    np.mean(
                        [
                            report["by_target_count"][c]["cramer_rao_rmse"][parameter] ** 2
                            for c in counts
                        ]
                    )
                )
            )
            for parameter in NAMES[:2]
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("what", nargs="?", choices=("floor", "speed"), default="floor")
    parser.add_argument("--steps", type=int, nargs="+", default=[50, 400])
    parser.add_argument("--scenes", type=int, default=1000, help="scenes per target count or group")
    parser.add_argument("--seed", type=int, default=4_000_000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--append", action="store_true", help="keep the walk lengths already in the output file"
    )
    args = parser.parse_args()
    if args.what == "speed":
        name, report = "speed_information", speed_information(args.scenes, args.seed, args.workers)
        report = {"seed": args.seed, **report}
    else:
        name = "information_limits"
        report = {
            "prior_sd": dict(zip(NAMES, ((HIGH - LOW)[:3] / np.sqrt(12.0)).tolist(), strict=True)),
            "seed": args.seed,
            "steps": {
                str(steps): limits(steps, args.scenes, args.seed, args.workers)
                for steps in args.steps
            },
        }
    output = args.output or Path(f"data/{name}.json")
    if args.append and args.what == "floor" and output.exists():
        kept = json.loads(output.read_text())
        merged = {**kept["steps"], **report["steps"]}
        report["steps"] = dict(sorted(merged.items(), key=lambda item: int(item[0])))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
