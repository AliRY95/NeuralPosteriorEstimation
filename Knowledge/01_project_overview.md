# 01 Project overview

> Agent note: may be wrong or outdated; check the source and edit freely. Last checked: 2026-11-29.

## What the project is

Simulation-based inference of how natural killer (NK) cells move towards target cells, presumably cancer cells (the code
calls the chemoattractant field the "cancer field").

- **Forward model.** An NK cell is a random walker whose turns are biased towards the gradient of a chemoattractant that
  stationary targets emit. See `02`.
- **Inference.** Neural posterior estimation (NPE) with the `sbi` package: simulate from the prior, train a conditional density
  for `(kappa, d_tau, target_L, s)`, sample it for an observed track and its targets. Training is single-round.
- **Data.** Three Nikon ND2 recordings (Donor 1, no treatment). The cell types in them are a guess. See `05` and `08`.
- **Limits.** How accurate any such inference can be is computed exactly. See `09`.

## Where it stands (2026-11-29)

| parameter | existing 50-sample network | exact floor | 400-sample network | exact floor |
|---|---|---|---|---|
| kappa | 0.475 | 0.380 | 0.201 | 0.154 |
| d_tau | 0.0501 | 0.0467 | 0.0279 | 0.0220 |
| target_L, 1 target | 22.9 | 22.4 (prior SD 22.8) | 22.9 | 22.4 (prior SD 22.8) |
| target_L, 2–5 targets | 21.4–23.9 | 21.3 | 19.4–21.0 | 16.4 |

- Numbers are RMSE of the posterior mean on simulated scenes. `s` is read off almost exactly from noise-free walks.
- Compare a network with its floor by two measures, `09`: how far its RMSE is above the floor, and which share of the reduction in variance
  it achieves. At 50 samples the summary network achieves 90 % for `kappa`, 73 % for `d_tau` and 38 % for `target_L` (2–5 targets). At 400
  samples 98 %, 90 % and about 47 %. `target_L` has the most left to learn. All floors use the turns only. The speed reveals `target_L` exactly in
  noise-free walks, even with one target, but realistic noise hides it (`09`).
- A graph embedding of the scene is **as accurate as** the summaries for these three parameters if `s` is not among its outputs, and not better (about 1 % for
  `d_tau`). With `s` it learns nothing about `target_L` (two seeds with `s`, one without, `10`).
- **Current scope, set by the user on 2026-11-29:** train on simulated walks only, ignore the experimental data, and judge networks on
  synthetic test scenes drawn by the same generator as the training scenes (another seed). Inferring measured tracks comes later.
  Nothing has been trained on measured data. The only thing training takes from them is the placement radius of 80.
- Two graph networks exist: one for the same problem as the summaries, and one on a graph of cells with their own parameters (`10`).
- Nothing can be inferred from the measured tracks yet. They do not resemble the model: localisation noise on nearly still cells, and
  tracking errors. See `08`.

## History

1. Single target, linear field, MAF and transformer (`myNPE.py`).
2. Single target, cancer field (Bessel kernel).
3. Experimental pipeline: ND2 → tracks → NK/target pairs → inference → first-passage comparison.
4. Multi-target model with summary statistics (latest of the user's commits).
5. 2026-11-29: information limits, graph network, bug fixes.

## Glossary

- **kappa**: concentration of the turn angles; higher means straighter walks.
- **d_tau**: how strongly the mean turn points towards the gradient.
- **target_L**: decay length of the field (in `physical_length` mode). **s**: speed, per simulation time unit.
- **NPE**: neural posterior estimation. **MAF**, **NSF**: masked autoregressive and neural spline flows.
- **MFPT**: mean first passage time. **Exact floor**: see `09`.
