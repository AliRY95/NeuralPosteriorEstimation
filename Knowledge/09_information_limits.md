# 09 Information limits

> Agent note: may be wrong or outdated; check the source and edit freely. Last checked: 2026-11-29.
> Derivations: [methodology.tex](../manuscript/methodology.tex). Code: `information_limits.py`. Results: `data/information_limits.json`.

## Question

How accurate can *any* method be, and are the networks there yet?

## Method

1. **Exact floor.** Suppose every turn is observed. The likelihood of the turns is closed form, so the posterior of
   `(kappa, d_tau, target_L)` is computed exactly on a grid, without training. Network inputs are a function of that path, so no
   network can have a lower mean squared error on average. The floor may not be reachable, because turns between samples are hidden.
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

Checks: the exact posterior is calibrated. The bound lies below the floor in all cases and agrees with it within a few percent.
The `kappa` bound shares no code with the exact posterior, and the `d_tau` bound shares only the geometry of the turns.

## Reading

- **Use two measures.** Excess over the floor (RMSE) hides failure where the floor is near the prior. The learned share
  (reduction in variance achieved / reduction allowed by the floor) hides the remaining error where the prior is wide. Report both.
- **50 samples, summary network:** excess 19 / 7 / 5 % and learned share 90 / 73 / 38 % for `kappa` / `d_tau` / `target_L` (2–5 targets).
  A perfect network would gain at most 16 / 6 / 5 % in RMSE. The floor sees turns between samples, so some of it is unreachable.
- **400 samples:** the existing checkpoint is 31 / 27 / 18 % above the floor. Its learned shares are 98 / 90 / about 47 %, so `target_L`
  has the most left to learn. Floor and network were measured on different scenes.
- **Longer walks matter most:** eight times the turns lowers the floors of `kappa` and `d_tau` by factors of 2.5 and 2.1.
- **One target says nothing about `target_L`**, whatever the method.
- All of this is for noise-free walks.
