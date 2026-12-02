# 06 Results

> Agent note: may be wrong or outdated; check the source and edit freely. Last checked: 2026-12-01.
> Limits are in `09`. The networks trained with position noise (summaries, scene GNN, cell graph) are in `10`, and the current
> state is in `01`.

Accuracy of the checkpoints in `NN/`, all trained on noise-free walks before 2026-11-29. RMSE of the posterior mean on 500 simulated
scenes, with coverage of nominal 90 % intervals. Prior SD: 0.866, 0.0577, 22.8, 0.863.

| checkpoint | kappa | d_tau | target_L | s | coverage in % (kappa / d_tau / target_L / s) |
|---|---|---|---|---|---|
| `multitarget_summary` (50 samples, MAF) | 0.475 | 0.0501 | 22.8 | 0.0063 | 86 / 80 / 76 / 96 |
| the same, one target only (500 scenes) | 0.474 | 0.0503 | 22.9 | 0.0059 | 85 / 80 / 76 / 96 |
| `multitarget_physical` (raw input, MAF) | 0.781 | 0.0555 | 22.7 | 0.125 | 85 / 80 / 78 / 91 |
| `multitarget_summary_400` (400 samples, NSF) | 0.201 | 0.0279 | 20.9 | 0.0036 | 88 / 90 / 89 / 95 |
| the same, one target only (500 scenes) | 0.198 | 0.0275 | 22.9 | 0.0037 | 88 / 91 / 90 / 94 |

- The MAF checkpoints have intervals that are too narrow for `d_tau` and `target_L`. NSF models with the same inputs do not (`10`),
  so this is a property of those checkpoints.
- The 50- and 400-sample checkpoints differ in length, flow and number of simulations, so they do not isolate the effect of length.
  The exact floors in `09` do.
- `data/single_target_comparison.json` compares the old experimental checkpoint with the raw multi-target one on the same
  one-target scenes: `s` RMSE 0.31 against 0.13, the other parameters nearly equal and near the prior.

No experimental inference on disk should be used (`08`).

Figures of inferred against true values: `plot/inferred_vs_true/` (from `plot_inferred_vs_true.py`, git-ignored, can be regenerated from the trained networks).
Older accuracy plots came from an evaluation that reused the training seed and were deleted.
