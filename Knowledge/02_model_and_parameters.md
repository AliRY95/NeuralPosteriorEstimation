# 02 Model, parameters and observation encodings

> Agent note: may be wrong or outdated; check the source and edit freely. Last checked: 2026-12-01.

## 1. Chemoattractant field (`simulator_trajectory.py`)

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

## 2. Walker dynamics (`simulate_codling_walk`)

Let `h` be the heading and `x` the position. At each step:

1. Draw `dt ~ Exponential(rate = lambda)`. `lambda = 1` in all trained configs. The simulator default is 0.5.
2. Preferred heading `psi(x) = arg grad C(x)`. For a single target this points at the target,
   and it does not depend on `p` or `Q`.
3. Turn: `delta = wrap(h - psi)`, mean turn `mu = -d_tau * delta`, turn `Delta ~ VonMises(mu, kappa)`,
   new heading `h <- h + Delta`. Config `turn_bias_mode = "wrapped"` uses the shortest signed difference.
   The default `"legacy"` uses the raw difference.
4. Adaptive speed: `v(x) = s * f(x)`, with `f = exp(-|grad C| / G)` when `|grad C| <= G`, and `f = 0`
   otherwise. Here `G = max_i Q_i / (2 pi) * sqrt(p) * K1(c)`, where `c = config["slow_down_radius"]` (default `1e-4`) is the distance, in
   units of the decay length, at which the walker stops. With the default the slow-down is 0.006 % at `r = L`, 0.1 % at `0.1 L` and 1 % at `0.01 L`:
   effectively constant speed, except in noise-free data, which resolve it (`09`). The linear field has no target, so the speed is constant there.
5. Move: `x <- x + v(x) * dt * (cos h, sin h)`, and time advances by `dt`. The walk stops when `t >= T_max`.

Where the gradient underflows to zero in floating point (`sqrt(p) r` above about 700, which `direct` mode reaches), the direction is
computed from scaled Bessel functions.

**The size of the gradient does not enter the turning, only its direction.** A cell is attracted the same way at any distance (`08`, open question).

Two consequences:

- For one target the direction does not depend on the decay length, so turns carry no information about `target_L`. For several
  targets it does, through the weights `K1(r_i / L)`.
- The speed only sets the unit of length: scaling `s`, `target_L` and all positions together changes nothing. In noise-free walks
  the longest of the recorded steps equals `s` (median relative difference 5e-5).

## 3. Parameters, priors and prior SDs

| model (checkpoint family) | theta | prior box | prior SD |
|---|---|---|---|
| multi-target (`NN/multitarget*`) and experimental (`NN/experimental_final`) | kappa, d_tau, target_L, s | [1,4], [0.1,0.3], [1,80], [0.01,3] | 0.866, 0.0577, 22.8, 0.863 |
| cell graph (`cell_scene.py`): each NK cell / each target | kappa, d_tau, s / L | [1,4], [0.1,0.3], [0.3,3] / [1,80] | 0.866, 0.0577, 0.779 / 22.8 |
| older single-target cancer (`NN/cancer`) | kappa, d_tau, target_L | [1,4], [0.1,0.3], [4,8] (legacy) | — |
| older experimental (`NN/experimental`, `NN/experimental_direct`) | same 4 | `s` up to 0.5, `target_L` [4,8] or [1,80] | — |
| linear field (`myNPE.py`, `NN/posterior_trans`) | kappa, d_tau | [1,8], [0.01,0.15] | — |

Prior SDs are `(high - low) / sqrt(12)`. The validation scripts compare RMSE against the
"prior midpoint" RMSE, which equals the prior SD.

Other simulator settings in the trained configs: `T_max = 49` for 50 samples at integer times (multi-target),
`T_max = 50` (experimental), `T_max = 399` (`multitarget_summary_400`). The NK starts at the origin with a
uniform random heading. The experimental model starts at `(-d, 0)` with heading 0 (`theta_init = 0`).

## 4. Scenes

**One NK cell (`multitarget_model.simulate_scene`).**

- 1–5 targets, placed uniformly by area in a disk of `radius = 80` around the NK start.
  This radius is the "80 µm" in the readme.
- The radius is used directly as simulator distance. It is not converted from µm. It came from mislabelled tracks (`08`).
- All targets share one `target_L`.

**Several cells (`cell_scene.py`, for the cell graph).**

- 1–6 NK cells and 1–5 targets, all placed uniformly in a disk of radius 80, so the NK cells do not start at its centre. Every
  combination of counts is equally frequent.
- Every NK cell has its own `kappa`, `d_tau` and `s`, every target its own `L` (`"L"` in a target's entry). The preferred direction
  then weights each target by `K1(r/L)/L`. The NK cells walk independently of each other.
- Position noise is relative to each NK cell's own `s`.

## 5. Observation encodings (`multitarget_model.py`)

Positions are linearly interpolated to `sequence_length = 50` times. Optional `position_noise` adds Gaussian noise (relative to `s`) to the recorded
positions before encoding; the training and test scripts use 1 % by default (`10`).

- **Raw** (`encode_observation`): 50 × (x, y, t) relative to the start, followed by five
  distance-sorted target slots (x, y, presence). Length 165.
- **Summary** (`encode_summary`): 57 invariant statistics, in this order.
  - turning: `mean_cos, w_mean_cos, std_cos, mean_cos2, mean_cos_lag2, mean_cos_lag3, frac_straight,
    frac_sharp, fast_mean_cos, fast_std_abs` (10)
  - turn-angle quantiles at 10, 25, 50, 75, 90 % (5)
  - speed: `mean_speed, std_speed, cv_speed` (3) and speed quantiles at 5, 10, 25, 50, 75, 90, 95, 100 % (8)
  - path: `total_path, net_disp, tortuosity` (3)
  - target proximity: `n_targets, d1, d2, min_d_ever, max_d_ever, final_d, delta_d_nearest,
    radial_progress_frac` (8). `d2` is set to 120 when there is one target.
  - chemotaxis: for each reference length in (2, 8, 25, 70), five values `cos_align, cos_align_end,
    slope, corr, cos_gain` (20)

## 6. Units and time

- Simulator distance units are used for the multi-target radius, the experimental initial distances and
  the decay length. The experimental trainer feeds the observed micrometre distances in as simulator units.
- `s` is distance per simulation time unit. Every experimental window is mapped onto 50 units, so a unit lasts
  `duration_s / 50` seconds and differs between pairs. The number of turns in a window (about 50) is an assumption.
