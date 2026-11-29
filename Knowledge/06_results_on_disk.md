# 06 Results already on disk

> Agent note: written by an AI agent on 2026-11-29 from the JSON and CSV files. Numbers are copied from the files.
> The interpretation lines are the agent's reading and are marked *(agent reading)*. Last checked: 2026-11-29.

## 1. Multi-target summary checkpoint, synthetic validation

Source: `NN/multitarget_summary/posterior_flat_multi_target_cancer.validation.json`. 500 scenes, 512 draws per
scene, 90 % marginal intervals. The RMSE is computed from the posterior mean (`samples.mean`) against the true
parameter *(verified in `test/validate_multitarget.py`)*.

| parameter | RMSE | prior-midpoint RMSE (= prior SD) | RMSE / prior SD | 90 % coverage |
|---|---|---|---|---|
| kappa | 0.475 | 0.867 | 0.55 | 0.862 |
| d_tau | 0.0501 | 0.0570 | 0.88 | 0.800 |
| target_L | 22.76 | 22.80 | 1.00 | 0.762 |
| s | 0.00626 | 0.853 | 0.007 | 0.962 |

By number of targets (RMSE; coverage of `target_L` in brackets):

| targets | kappa | d_tau | target_L | s |
|---|---|---|---|---|
| 1 | 0.463 | 0.0487 | 24.10 (0.67) | 0.0046 |
| 2 | 0.423 | 0.0521 | 22.25 (0.77) | 0.00595 |
| 3 | 0.519 | 0.0524 | 21.36 (0.82) | 0.00523 |
| 4 | 0.503 | 0.0487 | 23.88 (0.73) | 0.00780 |
| 5 | 0.461 | 0.0487 | 22.07 (0.82) | 0.00717 |

Held-out mean log-probability: 0.176 on 2000 scenes. By count: 0.255, 0.199, 0.295, 0.142, −0.013.

*(agent reading)* `s` is recovered very accurately. `kappa` is recovered partly. `d_tau` is only slightly better
than the prior. `target_L` is no better than the prior. For one-target scenes its 90 % intervals cover the truth
only 67 % of the time. If the decay length is not identifiable, the correct posterior is the prior, and the
expected coverage is about 90 %. So the intervals are too narrow, which is overconfidence. See `09`.

## 2. One-target validation (separate run)

Source: `NN/multitarget_summary/single_target_validation.json`. 500 one-target scenes.

| parameter | RMSE | coverage |
|---|---|---|
| kappa | 0.474 | 0.850 |
| d_tau | 0.0503 | 0.802 |
| target_L | 22.87 | 0.762 |
| s | 0.00592 | 0.956 |

## 3. Legacy versus multi-target checkpoint on the same single-target scenes

Source: `data/single_target_comparison.json`. 500 scenes per setting. Legacy = `NN/experimental_final`
(single-target experimental model). The "new" model is `NN/multitarget` (raw 165-dimensional input).

| setting | kappa | d_tau | target_L | s |
|---|---|---|---|---|
| legacy, training-time inputs | 0.794 | 0.0575 | 23.46 | 0.305 |
| legacy, inference-time inputs | 0.795 | 0.0573 | 23.39 | 0.324 |
| multi-target, same scenes | 0.764 | 0.0572 | 23.42 | 0.126 |
| multi-target, rotated scenes | 0.827 | 0.0575 | 23.35 | 0.123 |
| multi-target, training distribution | 0.758 | 0.0535 | 22.59 | 0.110 |

Prior-midpoint RMSE for these scenes: kappa 0.874, d_tau 0.0586, target_L 23.31, s 0.886.
Coverage (90 %) for `s` ranges from 0.82 to 0.86.

## 4. Experimental model, per pair (11 pairs, `NN/experimental_final`)

Source: `experimental_data/nk_inference_summary_experimental_final.csv`. Ranges below are over the 11 pair means.

| parameter | range of pair means | prior |
|---|---|---|
| kappa | 2.16 – 3.63 | [1, 4] |
| d_tau | 0.164 – 0.220 | [0.1, 0.3] |
| target_L | 38.9 – 42.1 | [1, 80] |
| s | 0.28 – 2.96 | [0.01, 3] |

*(agent reading)* The `target_L` means sit close to the prior midpoint of 40.5 for every pair. Their 90 %
intervals are wide (for pair 001, roughly 7.6 to 70). This is consistent with a parameter the data do not inform.

## 5. MFPT comparison (experimental, `NN/experimental_final`)

Source: `experimental_data/mfpt_experimental_final_individual.csv`, 11 pairs.

- Empirical first passage is available for 2 of 11 pairs: pair_004 (about 2667 s) and pair_006 (about 639 s).
- Simulated arrival fractions range from 0 to 0.6, so the simulated MFPT is often capped by the observation time.
- The capture radius used is 0.8 (simulator units) and the frame interval is 180.01 s.
- *(agent reading)* The MFPT comparison is exploratory. Only two pairs have an observed first passage.

## 6. Other outputs

- `experimental_data/mfpt_calibrated_comparison.csv`: uses a calibrated scale of micrometres per simulator unit
  (about 14.96 for pair 001). This is not the same convention as the training data. See `08`.
- `data/accuracy_results.csv` and `data/mfpt_results.csv`: older single-target runs. Provenance not recorded.
- `NN/posterior_trans.json` checkpoint: transformer, no recorded result file.
- Turn-resolved and summary-based Fisher benchmarks: see `09`.

## 7. Longer trajectories and raw input (added 2026-11-29)

Sources: `NN/multitarget_summary_400/*.validation.json`, `NN/multitarget_physical/*.validation.json` (raw 165-vector),
and `NN/multitarget/*.validation.json` (coverage only, no RMSE recorded).

| checkpoint | encoder | steps | κ | d_τ | L | s | coverage κ / d_τ / L / s |
|---|---|---|---|---|---|---|---|
| `multitarget_summary_400` | 57 summaries, NSF | 400 | 0.201 | 0.0279 | 20.9 | 0.0036 | 0.88 / 0.90 / 0.89 / 0.95 |
| `multitarget_physical` | raw 165, MAF | 50 | 0.781 | 0.0555 | 22.7 | 0.125 | 0.85 / 0.80 / 0.78 / 0.91 |

- 400-step model, per number of targets (RMSE): κ 0.21, 0.18, 0.22, 0.20, 0.20; d_τ 0.031, 0.029, 0.027, 0.028, 0.024;
  L 24.2, 21.0, 20.1, 19.4, 19.7 (for 1 to 5 targets).
- 400-step model, one-target validation: κ 0.198, d_τ 0.0275, L 22.9 (coverage 0.898), s 0.0037.
- *(agent reading)* Longer trajectories help far more than the encoder choice. The raw input at 50 steps is far worse than
  the summaries. The 400-step model is close to the turning-record bounds for κ and d_τ (`09`, `10`). Single-target `L` is at
  the prior level and calibrated, which matches the theory in `09`.
