# 01 Project overview

> Agent note: may be wrong or outdated; check the source and edit freely. Last checked: 2026-12-01.

## What the project is

Simulation-based inference of how natural killer (NK) cells move towards target cells, presumably cancer cells (the code
calls the chemoattractant field the "cancer field").

- **Forward model.** An NK cell is a random walker whose turns are biased towards the gradient of a chemoattractant that
  stationary targets emit. See `02`.
- **Inference.** Neural posterior estimation (NPE): simulate from the prior, train a network that returns the posterior of
  `(kappa, d_tau, target_L[, s])` for an observed track and its targets. Training is single-round. Scenes with one NK cell use flows from
  the `sbi` package; scenes with several cells use the cell graph, which has its own training loop (`10`).
- **Data.** Three Nikon ND2 recordings (Donor 1, no treatment). The cell types in them are a guess. See `05` and `08`.
- **Limits.** How accurate any such inference can be is computed exactly. See `09`.

## Where it stands (2026-12-01)

Networks trained and tested on simulated walks with 1 % position noise. RMSE of the posterior mean, followed by the excess over the exact
floor and the learned share (`09`):

| network | kappa | d_tau | target_L, 2–5 targets |
|---|---|---|---|
| summaries, one NK cell (2 seeds) | 0.450 (+20 %, 90 %) | 0.0505 (+7 %, 73 %) | 22.1 (+5 %, 39 %) |
| scene GNN without `s`, one NK cell (1 seed) | 0.449 (+19 %, 90 %) | 0.0500 (+6 %, 77 %) | 22.2 (+5 %, 35 %) |
| cell graph, 1–6 NK cells (2 seeds, scenes of its own) | 0.440 (+16 %, 92 %) | 0.0495 (+6 %, 76 %) | 21.2 (+6 %, 60 %) |
| guessing the prior mean | 0.866 | 0.0577 | 22.8 |

- **One NK cell:** use the summary network. The scene GNN is no more accurate and trains nine times longer. With `s` among its outputs it
  learns nothing about `target_L` (`10`).
- **Several cells:** use the cell graph. It pools NK cells: six bring the error of `L` to 19.6 (floor 17.7). Its scenes differ from the
  others (each target has its own `L`, NK cells start anywhere in the disk), so its row is not a ranking.
- `target_L` has the most left to learn. The floors see turns between samples that no network sees, so part of the remaining gap cannot be
  closed. Longer walks are the main lever for `kappa` and `d_tau` (`09`): the existing 400-sample checkpoint reaches 0.201 and 0.0279
  (noise-free, `06`).
- The noise level (1 % of a step) is a placeholder, and the user has open decisions about the model: an attraction that fades with distance,
  and the speed near targets (`08`).
- **Current scope, set by the user on 2026-11-29:** train on simulated walks only, ignore the experimental data, and judge networks on
  synthetic test scenes drawn by the same generator as the training scenes (another seed). Inferring measured tracks comes later.
  Nothing has been trained on measured data. The only thing training takes from them is the placement radius of 80.
- Nothing can be inferred from the measured tracks yet. They do not resemble the model: localisation noise on nearly still cells, and
  tracking errors. See `08`.

## History

1. Single target, linear field, MAF and transformer (`myNPE.py`).
2. Single target, cancer field (Bessel kernel).
3. Experimental pipeline: ND2 → tracks → NK/target pairs → inference → first-passage comparison.
4. Multi-target model with summary statistics (the latest of the user's commits before 2026-11-29).
5. 2026-11-29: information limits, bug fixes, scene GNN, cell graph.
6. 2026-11-29 and 30: position noise; summaries and both graph networks retrained with it; scene comparison without `s`.

## Glossary

- **kappa**: concentration of the turn angles; higher means straighter walks.
- **d_tau**: how strongly the mean turn points towards the gradient.
- **target_L**: decay length of the field (in `physical_length` mode). **s**: speed, per simulation time unit.
- **summaries**: 57 hand-made statistics of a scene (`02`). **scene GNN**, **cell graph**: the two graph networks (`10`).
- **Exact floor**, **excess**, **learned share**: see `09`.
- **NPE**: neural posterior estimation. **MAF**, **NSF**: masked autoregressive and neural spline flows.
- **MFPT**: mean first passage time.
