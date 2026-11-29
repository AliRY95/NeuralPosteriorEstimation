# 09 Cramér–Rao / Fisher-information analysis

> Agent note: written by an AI agent on 2026-11-29. The full derivation and discussion are in
> [../manuscript/methodology.tex](../manuscript/methodology.tex). Numbers here are copied from
> [../manuscript/crb_results.json](../manuscript/crb_results.json), produced by one run of
> [../manuscript/crb_analysis.py](../manuscript/crb_analysis.py). The results are **preliminary**. Last checked: 2026-11-29.

## Question

Is the NPE at the limit of what the data can tell us? The validation RMSE is `s` 0.006, `kappa` 0.48,
`d_tau` 0.050 and `target_L` 22.8, against prior SDs 0.86, 0.058, 22.8 and 0.86.

## What was computed

1. **Turning record (idealised, exact for its model).** The data are the inter-turn times and turn angles.
   The Fisher information has this structure, with `A = I1/I0` and `V = 1 - A/kappa - A^2`:
   - `I_kappa,kappa = E[K] * V(kappa)`, where `K` is the number of turns.
   - `I_kappa,a = 0` for every other parameter. So `kappa` is information-orthogonal to the rest.
   - `I_ab = kappa * A * E[sum_k d_a mu_k * d_b mu_k]` for `a, b` in `{d_tau, L, s}`.
   For one target, `d_L psi = 0` at fixed positions, so `L` enters only through the adaptive-speed factor.
2. **Summary statistics (what the NPE can use).** A Gaussian approximation, `I_S = J^T Sigma^-1 J`, with `J`
   estimated by central differences with common random numbers. A Bayes surrogate adds the prior precision.
   This approximation is rough. It omits the covariance-derivative term.

Settings: 40 scenes (8 per count of targets 1–5), truths drawn from the prior, 800 walks per parameter point,
200 walks for the turning record, step 0.05 prior SD (0.25 for `kappa`).

## Results (RMS over scenes)

| parameter | prior SD | NPE RMSE | turning, unbiased | turning, Bayes | summary, unbiased | summary, Bayes |
|---|---|---|---|---|---|---|
| kappa | 0.866 | 0.475 | 0.485 | 0.409 | 0.561 | 0.450 |
| d_tau | 0.0577 | 0.0501 | 0.081 (L unknown) | not computed | 0.0577 | 0.0378 |
| target_L | 22.8 | 22.8 | numerically infinite for 1 target; median 394 | not computed | 9120 | 19.7 |
| s | 0.863 | 0.00626 | not computed | not computed | 0.023 (unstable) | 0.00077 (unstable) |

Per number of targets, NPE RMSE against the Bayes surrogates (summary for `d_tau` and `L`, turning for `kappa`):

| targets | kappa NPE | kappa turning Bayes | d_tau NPE | d_tau summary Bayes | L NPE | L summary Bayes |
|---|---|---|---|---|---|---|
| 1 | 0.463 | 0.387 | 0.0487 | 0.0454 | 24.1 | 22.2 |
| 2 | 0.423 | 0.425 | 0.0521 | 0.0402 | 22.2 | 19.9 |
| 3 | 0.519 | 0.348 | 0.0524 | 0.0368 | 21.4 | 20.5 |
| 4 | 0.503 | 0.452 | 0.0487 | 0.0322 | 23.9 | 18.0 |
| 5 | 0.461 | 0.423 | 0.0487 | 0.0330 | 22.1 | 17.5 |

Checks that passed: the numerical `kappa` entry of the turning record equals the closed form in every count group,
which confirms the orthogonality. The turning `kappa` bound at `kappa = 2.5` with 49 turns is `0.433` unbiased and
`0.387` Bayes.

## How to read it

- **`kappa`: at the limit of the turning information.** The NPE is at the unbiased turning bound (0.475 against 0.485).
  It is about 16% above the Bayes turning bound. Sampled positions are a coarser observation, so most of that gap is
  probably not recoverable from this observation.
- **`target_L`, one target: no information from the direction.** The posterior should equal the prior, so
  the best RMSE is the prior SD. The NPE is at 24.1. Its 90% intervals cover only 67% of truths, which is about
  seven standard errors low. The network is probably reading the speed effect of about 1e-5, which only the
  noise-free simulator shows. This is a hypothesis to test (see `08`).
- **`target_L`, several targets: weak information.** The Bayes surrogate is 17.5–20.5, and the NPE is 21.4–23.9.
  This is a reason to check, not a result.
- **`d_tau`: inconclusive.** The NPE is only slightly better than the prior. The unbiased summary bound (0.042–0.079)
  is below the unbiased turning bound (0.067–0.099) in every count group. One expects summaries to carry no more
  information than the full turn record, so one approximation is poor. The NPE is within about 7% of the summary
  surrogate for one target and 30–50% above it for several targets.
- **`s`: no conclusion.** The summary-based bounds vary by more than two orders of magnitude between count groups.
  The observed RMSE is 0.7% of the prior SD, which is already small.
- **Calibration is a separate problem.** `target_L` and `d_tau` intervals are too narrow. No information bound fixes that.

## Checked afterwards: longer trajectories

The 400-step checkpoint (`NN/multitarget_summary_400`, NSF, about 400 turns per walk) gives κ RMSE 0.201 and d_τ RMSE 0.0279.
Scaling the turning-record bounds linearly to 398 turns gives κ 0.170 (Bayes 0.166) and d_τ 0.0285. The NPE is about 18%
above the κ bound and matches the d_τ bound. The linear scaling is an approximation. See `10_gnn_and_sbi_investigation.md`.

## Caveats

- Simulations are noise-free. Experimental data are not. Every bound here must be recomputed with a measurement model.
- The turning-record bound is for an observation the NPE does not see (sampled positions at integer times).
- The summary-based numbers depend on a Gaussian approximation and a pseudo-inverse. Treat them as rough.
- The Bayes numbers use a Gaussian surrogate of the uniform prior. They are heuristic.
- `manuscript/crb_results.json` contains `Infinity` values, which are valid for Python's `json` but not strict JSON.

## Next steps (from the manuscript)

- Test the speed hypothesis: rerun validation with the adaptive speed switched off, and check whether the one-target `target_L`
  coverage returns to about 0.9.
- Recalibrate `target_L` and `d_tau` (sbi offers SBC and TARP diagnostics).
- Compute a bound for sampled positions, and a bound with measurement noise.
