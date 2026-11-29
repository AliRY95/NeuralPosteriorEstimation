# 01 Project overview

> Agent note: written by an AI agent on 2026-11-29 from reading the code, the readme and the output files.
> Last checked: 2026-11-29. Verify before relying on it.

## What the project is

Simulation-based inference (SBI) of how natural killer (NK) cells move towards target cells.
The working assumption is that the targets are cancer cells, because the code calls the
chemoattractant field the "cancer field" *(inferred from naming)*.

- **Forward model.** An NK cell is a correlated random walker. Its turning is biased towards a
  chemoattractant field that the stationary targets emit. The field is a sum of modified Bessel
  kernels, `K0`. Details are in `02_model_and_parameters.md`.
- **Inference.** Neural posterior estimation (NPE) from the `sbi` package. Simulations from the prior
  train a conditional density estimator (MAF or NSF). The posterior for `(kappa, d_tau, target_L, s)`
  is then sampled given an observed trajectory and its target positions.
- **Data.** Time-lapse Nikon ND2 recordings. Three recordings, all "Donor 1, No Treatment",
  101 frames, four channels, 512 × 512 pixels, roughly 180 s per frame *(verified from the files)*.
- **Checks.** Mean first passage time (MFPT) comparisons between simulated and observed trajectories,
  and synthetic validation of posterior coverage and RMSE.

## How the project developed (from the git history)

1. Single-target linear-field walker and MAF/transformer posteriors (`myNPE.py`, `restartNetwork.py`).
2. Single-target cancer field with a Bessel kernel. The analytical gradient and adaptive speed were added.
3. Experimental pipeline: ND2 → tracks → NK/target pairs → fixed-target coordinates → inference → MFPT check.
4. Multi-target model with 1–5 stationary targets, summary-statistic and raw encodings, validation scripts.
   This is the latest commit, `Multi Target Support`, and the code added after it is part of `ed3749a`.

## Where it stands (as of 2026-11-29)

- The multi-target summary model is the most complete model. Its validation RMSE is good for `s`
  (about 0.006), moderate for `kappa` (about 0.48), weak for `d_tau` (about 0.050 against a prior SD of
  0.058) and no better than the prior for `target_L` (about 22.8 against a prior SD of 22.8). Numbers are
  in `06_results_on_disk.md`.
- The readme says the results do not establish experimental validity. Open items named there: calibrating
  time and speed units to the experiment, the NK/target labels (which are a mobility-based guess), and the
  identifiability of the decay length.
- The Cramér–Rao benchmark (`09`) and the GNN/sbi investigation (`10`) were added on 2026-11-29.

## Glossary

- **NK**: natural killer (immune) cell. The walker.
- **Target**: stationary source of the chemoattractant, presumably a cancer cell *(inferred)*.
- **kappa**: concentration of the von Mises turning distribution. Higher means straighter walks.
- **d_tau** (`d_τ`): chemotactic sensitivity. How strongly the mean turn points towards the target direction.
- **target_L** (`L`): decay length of the field, in simulator distance units. How it maps to the
  parameter `p` depends on `target_L_mode`. See `02`.
- **s**: speed, in distance units per simulation time unit.
- **NPE / SNPE**: neural posterior estimation (sequential variants are named SNPE). The code trains
  single-round NPE from the prior, not sequentially *(verified: no sequential loop in the code)*.
- **MAF / NSF**: masked autoregressive flow / neural spline flow, the density estimators used.
- **MFPT**: mean first passage time to a capture radius around a target.
- **ND2**: Nikon microscopy file format.
