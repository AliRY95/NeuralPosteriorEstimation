"""Fisher-information benchmarks for the multi-target posterior.

Scenes follow the training distribution: the NK cell starts at the origin with
a uniform random heading, 1-5 stationary targets lie uniformly by area within
RADIUS of the origin, and the parameters theta = (kappa, d_tau, target_L, s)
are drawn uniformly from the prior box. For every scene two quantities are
computed at the drawn truth theta0:

1. Gaussian Fisher information of the 57 summary statistics used by the NPE,
       I_S = J^T Sigma^+ J,   J = d mean(S) / d phi,   Sigma = cov(S),
   with phi_j = theta_j / SD_j (SD_j = prior standard deviation). J is a
   central finite difference using common random numbers (same walk seeds at
   every parameter point). This is the information the NPE can use, under a
   Gaussian approximation. Note: the von Mises sampler consumes a
   kappa-dependent number of uniforms, so common random numbers are weaker
   for kappa; the kappa step is therefore larger (KAPPA_STEP).

2. Turn-resolved Fisher information for (kappa, d_tau, target_L). The data are
   the turn angles and inter-turn times of the walk, positions are replayed
   deterministically, and the speed term is omitted. This is an idealised
   reference, not a bound on the summary-based NPE.

Run from the repository root:  python manuscript/crb_analysis.py
Writes manuscript/crb_results.json.
"""

from __future__ import annotations

import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.special import iv, kv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from multitarget_model import SEQUENCE_LENGTH, encode_summary  # noqa: E402
from simulator_trajectory import Target, cancer_fields_gradient, simulate_codling_walk  # noqa: E402

LOW = np.array([1.0, 0.1, 1.0, 0.01])
HIGH = np.array([4.0, 0.3, 80.0, 3.0])
SD = (HIGH - LOW) / np.sqrt(12.0)
NAMES = ("kappa", "d_tau", "target_L", "s")
RADIUS = 80.0
T_MAX = float(SEQUENCE_LENGTH - 1)
N_FEATURES = 57
N_SAMPLES = 800
N_TURN_WALKS = 200
SCENES_PER_COUNT = 8
COUNTS = (1, 2, 3, 4, 5)
MASTER_SEED = 20261129
EPS = 1e-4  # adaptive-speed threshold used by the simulator
KAPPA_STEP = 0.25
STEP_FRACTION = 0.05


def wrap(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


def walk(theta, targets, seed_seq):
    """One walk with the training configuration: returns summary, trajectory, initial heading."""
    kappa, d_tau, target_l, s = (float(v) for v in theta)
    rng = np.random.default_rng(seed_seq)
    theta_init = float(rng.uniform(0.0, 2.0 * np.pi))
    config = {
        "field_type": "cancer",
        "target_L_mode": "physical_length",
        "turn_bias_mode": "wrapped",
        "target_Q": 0.01,
        "targets": [{"x": float(x), "y": float(y)} for x, y in targets],
        "T_max": T_MAX,
        "lambda_": 1.0,
        "s": s,
        "theta_init": theta_init,
    }
    traj = simulate_codling_walk({"kappa": kappa, "d_tau": d_tau, "target_L": target_l}, config, rng)
    times = np.arange(SEQUENCE_LENGTH, dtype=float)
    positions = np.column_stack(
        (np.interp(times, traj.t, traj.x), np.interp(times, traj.t, traj.y))
    )
    summary = encode_summary(
        times, positions, targets, radius=RADIUS, sequence_length=SEQUENCE_LENGTH
    )
    return summary, traj, theta_init


def direction(x, y, target_list, target_l):
    """Preferred heading psi(x; L) = arg grad C(x), with the simulator's parameterisation."""
    gx, gy = cancer_fields_gradient(x, y, target_list, 1.0 / target_l**2)
    return np.arctan2(gy, gx)


def turn_statistics(traj, theta, target_list):
    """Per-walk sums over turns k = 2..K (the first turn needs the unobserved initial heading)."""
    kappa, d_tau, target_l, _ = theta
    a1 = iv(1, kappa) / iv(0, kappa)
    v_kappa = 1.0 - a1 / kappa - a1**2
    headings = traj.segment_angles
    h_l = 1e-4 * target_l
    n = s_dd = s_ll = s_dl = 0.0
    for k in range(2, len(headings) + 1):
        h_prev = headings[k - 2]
        xp, yp = traj.x[k - 1], traj.y[k - 1]
        psi = direction(xp, yp, target_list, target_l)
        delta = wrap(h_prev - psi)
        psi_l = wrap(
            direction(xp, yp, target_list, target_l + h_l)
            - direction(xp, yp, target_list, target_l - h_l)
        ) / (2.0 * h_l)
        n += 1.0
        s_dd += delta**2
        s_ll += psi_l**2
        s_dl += delta * psi_l
    return n, v_kappa, a1, s_dd, s_ll, s_dl


def invert_or_inf(matrix):
    try:
        return np.linalg.inv(matrix)
    except np.linalg.LinAlgError:
        return np.full(matrix.shape, np.inf)


def scene_task(args):
    scene_id, count = args
    rng = np.random.default_rng(np.random.SeedSequence([MASTER_SEED, scene_id]))
    radial = RADIUS * np.sqrt(rng.uniform(size=count))
    angle = rng.uniform(0.0, 2.0 * np.pi, size=count)
    targets = np.column_stack((radial * np.cos(angle), radial * np.sin(angle)))
    target_list = [Target(float(x), float(y), 0.01) for x, y in targets]
    theta0 = rng.uniform(LOW, HIGH)

    step = np.minimum(STEP_FRACTION * SD, 0.5 * theta0)
    step[0] = min(KAPPA_STEP, 0.5 * theta0[0])
    points = [theta0.copy()]
    for j in range(4):
        up, down = theta0.copy(), theta0.copy()
        up[j] += step[j]
        down[j] -= step[j]
        points.extend([up, down])

    sums = np.empty((len(points), N_SAMPLES, N_FEATURES))
    turn_rows = []
    for p, theta in enumerate(points):
        for i in range(N_SAMPLES):
            summary, traj, _ = walk(theta, targets, np.random.SeedSequence([MASTER_SEED, scene_id, i]))
            sums[p, i] = summary
            if p == 0 and i < N_TURN_WALKS:
                turn_rows.append(turn_statistics(traj, theta0, target_list))

    # Gaussian Fisher information of the summary statistics (standardised units).
    cov = np.cov(sums[0], rowvar=False)
    keep = np.diag(cov) > 1e-12
    cov_inv = np.linalg.pinv(cov[np.ix_(keep, keep)], rcond=1e-10, hermitian=True)
    jac = np.empty((4, int(keep.sum())))
    for j in range(4):
        dmu = (sums[1 + 2 * j].mean(axis=0) - sums[2 + 2 * j].mean(axis=0))[keep]
        jac[j] = dmu * SD[j] / (2.0 * step[j])
    fisher = jac @ cov_inv @ jac.T
    sd_unbiased = SD * np.sqrt(np.clip(np.diag(invert_or_inf(fisher)), 0.0, None))
    sd_bayes = SD * np.sqrt(np.clip(np.diag(invert_or_inf(fisher + np.eye(4))), 0.0, None))

    # Turn-resolved Fisher information for (kappa, d_tau, target_L), averaged over walks.
    kappa, d_tau, target_l, _ = theta0
    mats = []
    for n, v_kappa, a1, s_dd, s_ll, s_dl in turn_rows:
        mats.append(
            [
                [n * v_kappa, 0.0, 0.0],
                [0.0, kappa * a1 * s_dd, -kappa * d_tau * a1 * s_dl],
                [0.0, -kappa * d_tau * a1 * s_dl, kappa * d_tau**2 * a1 * s_ll],
            ]
        )
    fisher_turn = np.mean(mats, axis=0)
    scale = np.diag(SD[:3])
    sd_turn = SD[:3] * np.sqrt(np.clip(np.diag(invert_or_inf(scale @ fisher_turn @ scale)), 0.0, None))
    mean_turns = float(np.mean([row[0] for row in turn_rows]))

    return {
        "scene_id": scene_id,
        "count": count,
        "theta0": theta0.tolist(),
        "sd_summary_unbiased": sd_unbiased.tolist(),
        "sd_summary_bayes_surrogate": sd_bayes.tolist(),
        "sd_turn_resolved": sd_turn.tolist(),
        "mean_turns": mean_turns,
        "kappa_turn_closed_form_sd": float(1.0 / np.sqrt(mean_turns * (1.0 - (iv(1, kappa) / iv(0, kappa)) / kappa - (iv(1, kappa) / iv(0, kappa)) ** 2))),
        "n_summary_features_used": int(keep.sum()),
    }


def rms(values):
    values = np.asarray(values, dtype=float)
    return float(np.sqrt(np.mean(values**2)))


def main() -> None:
    tasks = []
    scene_id = 0
    for count in COUNTS:
        for _ in range(SCENES_PER_COUNT):
            tasks.append((scene_id, count))
            scene_id += 1
    workers = min(os.cpu_count() or 1, 8)
    with Pool(processes=workers) as pool:
        scenes = pool.map(scene_task, tasks)

    npe = json.loads(
        (ROOT / "NN/multitarget_summary/posterior_flat_multi_target_cancer.validation.json").read_text()
    )
    aggregates = {}
    for count in ("all",) + tuple(str(c) for c in COUNTS):
        rows = scenes if count == "all" else [r for r in scenes if str(r["count"]) == count]
        block = {"n_scenes": len(rows)}
        for key in ("sd_summary_unbiased", "sd_summary_bayes_surrogate"):
            block[key] = {
                name: rms([r[key][j] for r in rows]) for j, name in enumerate(NAMES)
            }
        block["sd_turn_resolved"] = {
            name: rms([r["sd_turn_resolved"][j] for r in rows]) for j, name in enumerate(NAMES[:3])
        }
        block["sd_turn_resolved_median"] = {
            name: float(np.median([r["sd_turn_resolved"][j] for r in rows]))
            for j, name in enumerate(NAMES[:3])
        }
        block["kappa_turn_closed_form_sd_rms"] = rms([r["kappa_turn_closed_form_sd"] for r in rows])
        reference = npe["rmse"] if count == "all" else npe["rmse_by_target_count"][count]
        block["npe_validation_rmse"] = {name: float(reference[name]) for name in NAMES}
        block["prior_sd"] = {name: float(SD[j]) for j, name in enumerate(NAMES)}
        aggregates[count] = block

    output = {
        "settings": {
            "n_samples_per_point": N_SAMPLES,
            "n_turn_walks_per_scene": N_TURN_WALKS,
            "scenes_per_count": SCENES_PER_COUNT,
            "counts": list(COUNTS),
            "radius": RADIUS,
            "master_seed": MASTER_SEED,
            "step_fraction_of_prior_sd": STEP_FRACTION,
            "kappa_step": KAPPA_STEP,
        },
        "aggregates": aggregates,
        "scenes": scenes,
    }
    out_path = Path(__file__).resolve().parent / "crb_results.json"
    out_path.write_text(json.dumps(output, indent=2))
    for count, block in aggregates.items():
        print(f"count={count:>3} scenes={block['n_scenes']}")
        for name in NAMES:
            print(
                f"   {name:>9}  summary-CRB={block['sd_summary_unbiased'][name]:.4g}"
                f"  summary-CRB(Bayes)={block['sd_summary_bayes_surrogate'][name]:.4g}"
                f"  NPE={block['npe_validation_rmse'][name]:.4g}"
                f"  prior-SD={block['prior_sd'][name]:.4g}"
            )
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
