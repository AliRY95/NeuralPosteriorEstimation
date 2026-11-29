# 02 Model, parameters and observation encodings

> Agent note: written by an AI agent on 2026-11-29 from `simulator_trajectory.py`, `multitarget_model.py`
> and the trainers. Line numbers are from that date. Last checked: 2026-11-29.

## 1. Chemoattractant field (verified, `simulator_trajectory.py` 55–70, 128–184)

Stationary targets `i` at positions `x_i` with strength `Q_i` (all `Q = 0.01` in the trained configs):

    C(x) = sum_i  Q_i / (2 pi) * K0( sqrt(p) * |x - x_i| )

The parameter `p` depends on `target_L_mode`:

| mode | p | meaning of target_L |
|---|---|---|
| `direct` | `p = target_L` | not a length |
| `physical_length` | `p = 1 / target_L^2` | decay length `L = target_L`, so `K0(r / L)` |
| `legacy` (simulator default) | `p = 10^(-target_L)` | not a length |

The multi-target trainer uses `physical_length`. The experimental trainer uses `direct`.

Gradient: `grad C(x) = - sum_i Q_i/(2 pi) * sqrt(p) * K1(sqrt(p) r_i) * (x - x_i)/r_i`, with `r_i = |x - x_i|`.

## 2. Walker dynamics (verified, `simulate_codling_walk`, lines 199–317)

Let `h` be the heading and `x` the position. At each step:

1. Draw `dt ~ Exponential(rate = lambda)`. `lambda = 1` in all trained configs. The simulator default is 0.5.
2. Preferred heading `psi(x) = arg grad C(x)`. For a single target this points at the target,
   and it does not depend on `p` or `Q`.
3. Turn: `delta = wrap(h - psi)`, mean turn `mu = -d_tau * delta`, turn `Delta ~ VonMises(mu, kappa)`,
   new heading `h <- h + Delta`. Config `turn_bias_mode = "wrapped"` uses the shortest signed difference.
   The default `"legacy"` uses the raw difference.
4. Adaptive speed: `v(x) = s * f(x)`, with `f = exp(-|grad C| / G)` when `|grad C| <= G`, and `f = 0`
   otherwise. Here `G = max_i Q_i / (2 pi) * sqrt(p) * K1(1e-4)`.
   The ratio `|grad C| / G` does not depend on `Q` or on the `sqrt(p)` prefactor. For a single target it is
   `K1(sqrt(p) r) / K1(1e-4)`, which is below about `1e-4 * K1` *(derived, see `09`)*.
5. Move: `x <- x + v(x) * dt * (cos h, sin h)`, and time advances by `dt`. The walk stops when `t >= T_max`.

Consequence *(derived)*: away from the target the speed is `s` to within about `1e-5`. The chemotactic
direction does not depend on `target_L` for a single target. The decay length therefore enters the
likelihood only through the speed factor, which is negligible. For several targets, `target_L` does change
the direction, through the relative weights `Q_i K1(r_i / L)`.

## 3. Parameters, priors and prior SDs

| model (checkpoint family) | theta | prior box | prior SD |
|---|---|---|---|
| multi-target (`NN/multitarget*`) and experimental (`NN/experimental_final`) | kappa, d_tau, target_L, s | [1,4], [0.1,0.3], [1,80], [0.01,3] | 0.866, 0.0577, 22.8, 0.863 |
| older single-target cancer (`NN/cancer`) | kappa, d_tau, target_L | [1,4], [0.1,0.3], [4,8] (legacy) | — |
| older experimental (`NN/experimental`, `NN/experimental_direct`) | same 4 | `s` up to 0.5, `target_L` [4,8] or [1,80] | — |
| linear field (`myNPE.py`, `NN/posterior_trans`) | kappa, d_tau | [1,8], [0.01,0.15] | — |

Prior SDs are `(high - low) / sqrt(12)` *(computed)*. The validation scripts compare RMSE against the
"prior midpoint" RMSE, which equals the prior SD.

Other simulator settings in the trained configs: `T_max = 49` for 50 samples at integer times (multi-target),
`T_max = 50` (experimental), `T_max = 399` (`multitarget_summary_400`). The NK starts at the origin with a
uniform random heading. The experimental model starts at `(-d, 0)` with heading 0 (`theta_init = 0`).

## 4. Multi-target scenes (verified, `multitarget_model.py` 258–303)

- 1–5 targets, placed uniformly by area in a disk of `radius = 80` around the NK start.
  This radius is the "80 µm" in the readme.
- The radius is used directly as simulator distance. It is not converted from µm *(verified in code)*.

## 5. Observation encodings (verified, `multitarget_model.py`)

Positions are linearly interpolated to `sequence_length = 50` times.

- **Raw** (`encode_observation`, lines 75–102): 50 × (x, y, t) relative to the start, followed by five
  distance-sorted target slots (x, y, presence). Length 165.
- **Summary** (`encode_summary`, lines 105–255): 57 invariant statistics, in this order.
  - turning: `mean_cos, w_mean_cos, std_cos, mean_cos2, mean_cos_lag2, mean_cos_lag3, frac_straight,
    frac_sharp, fast_mean_cos, fast_std_abs` (10)
  - turn-angle quantiles at 10, 25, 50, 75, 90 % (5)
  - speed: `mean_speed, std_speed, cv_speed` (3) and speed quantiles at 5, 10, 25, 50, 75, 90, 95, 100 % (8)
  - path: `total_path, net_disp, tortuosity` (3)
  - target proximity: `n_targets, d1, d2, min_d_ever, max_d_ever, final_d, delta_d_nearest,
    radial_progress_frac` (8). `d2` is set to 120 when there is one target.
  - chemotaxis: for each reference length in (2, 8, 25, 70), five values `cos_align, cos_align_end,
    slope, corr, cos_gain` (20)

## 6. Units and time (verified in code, open in meaning)

- Simulator distance units are used for the multi-target radius, the experimental initial distances and
  the decay length. The experimental trainer feeds the observed micrometre distances in as simulator units.
- `s` is distance per simulation time unit. Time is normalised, so `s` is not automatically a speed in
  seconds. The readme says experimental durations need calibration. The MFPT comparison uses a separate
  scale of about 15 µm per simulator unit for one pair. See `08`.
