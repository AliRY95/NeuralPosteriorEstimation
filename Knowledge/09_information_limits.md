# 09 Information limits

> Agent note: may be wrong or outdated; check the source and edit freely. Last checked: 2026-12-01.
> Derivations: [methodology.tex](../manuscript/methodology.tex). Code: `information_limits.py`. Results: `data/information_limits.json`.

## Question

How accurate can *any* method be, and are the networks there yet?

## Method

1. **Exact floor.** Suppose every turn is observed. The likelihood of the turns is closed form, so the posterior of
   `(kappa, d_tau, target_L)` is computed exactly on a grid, without training. It uses the **turns only** and leaves out the speed along the path.
   - For `kappa` and `d_tau` the floor is strict: given the positions, the speeds do not depend on them, so they can help only by revealing `L`,
     and knowing `L` exactly would lower these floors by at most 0.3 %.
   - For `target_L` it is the floor of the turns. In noise-free walks the speed determines `L`, see "The speed".
   - It may not be reachable, because turns between samples are hidden.
2. **Cramér–Rao bound for our case.** For a parameter uniform on `[a, b]` with Fisher information `I`, every estimator obeys
   `MSE >= mean of q`, where `-q'' + I q = 1` and `q(a) = q(b) = 0`. Without information this is the prior variance. With constant
   information it is `(1 - tanh(u)/u) / I`, `u = (b - a) sqrt(I) / 2`. The textbook bound `1/I` is for unbiased estimators and does not
   limit posterior means.
   - `kappa`: `I = T (1 - A/kappa - A²)`, `A = I1(kappa)/I0(kappa)`, `T` = number of turns.
   - `d_tau`: `I = kappa A E[sum of squared bearings]`.
   - `target_L`: zero for one target, so the bound is the prior SD. **Infinite for three or more targets**, because the preferred direction
     changes like 1/distance around points where the gradients cancel. No Cramér–Rao bound exists there; use the exact floor.

## Results (2000 scenes per target count)

| samples | parameter | prior SD | bound | floor, 1 target | floor, 2–5 targets | 90 % coverage of the exact posterior |
|---|---|---|---|---|---|---|
| 50 | kappa | 0.866 | 0.364 | 0.375 ± 0.006 | 0.382 ± 0.003 | 0.897 |
| 50 | d_tau | 0.0577 | 0.0444 | 0.0472 ± 0.0006 | 0.0465 ± 0.0003 | 0.902 |
| 50 | target_L | 22.8 | — | 22.4 ± 0.2 (theory 22.8) | 21.3 ± 0.1 | 0.906 |
| 400 | kappa | 0.866 | 0.150 | 0.151 ± 0.003 | 0.155 ± 0.001 | 0.897 |
| 400 | d_tau | 0.0577 | 0.0211 | 0.0220 ± 0.0005 | 0.0220 ± 0.0002 | 0.903 |
| 400 | target_L | 22.8 | — | 22.4 ± 0.2 (theory 22.8) | 16.4 ± 0.1 | 0.904 |

All floors for `target_L` are floors of the turns (see "The speed").

Checks: the exact posterior is calibrated. The bound lies below the floor in all cases and agrees with it within a few percent.
The `kappa` bound shares no code with the exact posterior, and the `d_tau` bound shares only the geometry of the turns.

## Reading

- **Use two measures.** Excess over the floor (RMSE) hides failure where the floor is near the prior. The learned share
  (reduction in variance achieved / reduction allowed by the floor) hides the remaining error where the prior is wide. Report both.
- **50 samples, summary network:** excess 19 / 7 / 5 % and learned share 90 / 73 / 38 % for `kappa` / `d_tau` / `target_L` (2–5 targets),
  noise-free. With 1 % position noise (two seeds): 20 / 7 / 5 % and 90 / 73 / 39 %. A perfect network would gain at most 16 / 6 / 5 % in RMSE.
  The floor sees turns between samples, so some of it is unreachable.
- **400 samples:** the existing checkpoint is 31 / 27 / 18 % above the floor. Its learned shares are 98 / 90 / about 47 %, so `target_L`
  has the most left to learn. Floor and network were measured on different scenes.
- **Longer walks matter most:** eight times the turns lowers the floors of `kappa` and `d_tau` by factors of 2.5 and 2.1.
- **The turns of one target say nothing about `target_L`.** The speed does, see below.
- **Longer walks are the main lever** for `kappa` and `d_tau`: see `python information_limits.py --steps 50 100 200 400`.
- The floors are computed from noise-free turns. Noise makes the turns less precise, so for the noisy walks of `10` they are lower bounds.

## The speed (`python information_limits.py speed`, `data/speed_information.json`)

The simulator's speed drops near targets: `s exp(-|V| / K1(slow_down_radius))`, `V = sum K1(r_i / L) u_i`. The default radius is 1e-4, so the drop is
0.006 % at `r = L`. The first version of these notes wrongly called the floor unbeatable for `target_L` because of this.

RMSE of `target_L` from turns and speeds (400 scenes per group, full path known, relative noise on every segment's speed, prior SD 22–23):

| stopping radius, in units of L | targets | 0 | 1e-6 | 1e-5 | 1e-4 | 1e-3 | 1 % | 5 % | 10 % |
|---|---|---|---|---|---|---|---|---|---|
| 1e-4 (present) | 1 | 0.1 | 2.1 | 7.6 | 15.9 | 20.7 | 22.0 | 22.2 | 22.2 |
| 1e-4 (present) | 2–5 | 0.1 | 2.7 | 5.4 | 12.5 | 18.6 | 21.2 | 21.6 | 21.6 |
| 0.1 | 1 | 0.0 | 0.1 | 0.2 | 0.5 | 2.2 | 7.7 | 13.8 | 16.3 |
| 0.1 | 2–5 | 0.0 | 0.1 | 0.2 | 0.3 | 2.7 | 5.6 | 10.7 | 13.7 |

- **Noise-free data determine `target_L` exactly, even with one target.** Rounding to single precision (1e-6) leaves an error of about 2. A
  measurement error of 1 % or more leaves nothing, so nothing is lost for measured tracks.
- **It can be exploited.** `python speed_artifact.py` trains a small network on the 20 cleanest steps, with the shortfall from the longest step scaled
  by 1e4: RMSE of `target_L` for one target 6.8 against 23.1 for guessing the prior mean (2000 noise-free test walks). Position noise of 1e-4 units
  gives 18.7, 1e-3 gives 22.4, more gives nothing (`data/speed_artifact.json`). A step is at most 3 units.
- None of the other networks sees the steps on that scale, and none uses it (their error in `target_L` with one target equals the prior SD).
- This is an artefact of noise-free simulation and not biology. Because of it, noise-free test sets are no test of `target_L` for any
  network that resolves such differences. That is why the training and test walks of `10` carry 1 % position noise, which removes it.
- A stopping radius of 0.1 or more would make `target_L` visible at realistic noise. Whether NK cells slow down that much is a biological question.
- For `kappa` and `d_tau` no speed information exists, so nothing here helps them. Only more turns do.
