# 05 Data, outputs and checkpoints

> Agent note: written by an AI agent on 2026-11-29 from the files on disk. Last checked: 2026-11-29.
> Git-ignored items are present locally but are not in the repository. Their names are listed so that
> nobody commits them by accident.

## Raw and derived experimental data (`experimental_data/`, git-ignored)

- `Donor_1_01_No_Treatment_1.nd2`, `Donor_1_02_No_Treatment_2.nd2`, `Donor_1_12_No_Treatment_3.nd2`.
  Each about 213 MB. Shape `T=101, C=4, Y=512, X=512`. Channels: Camera Cy5, Camera Cy3, Camera GFP,
  Brightfield *(verified with the `nd2` package, metadata only)*.
- `cleaned/*.csv`: one CSV per recording, one row per detection. Columns: file, cell_id, cell_type, channel,
  channel_name, emission_wavelength_nm, frame, time_s, x, y (µm), x_px, y_px, area_px, mean_intensity,
  mobility_um_per_min. Pixel size is 0.8 µm, inferred because `x = 0.8 * x_px` *(inferred from the values)*.
- `pairs/Donor_1_01_No_Treatment_1/`: `pairs.csv` (11 rows) and `pair_001.csv` … `pair_011.csv`.
  Only the first recording was paired.
- `nk_observations_fixed_target.csv`: 405 rows, 11 pairs, target at (1.0001, 1.0001).
- `experimental_model_data.csv`: 550 rows = 11 pairs × 50 frames. Columns: pair_id, frame_index, time_norm,
  x_relative_um, y_relative_um, initial_distance_um, frame_interval_s (≈ 180.01), duration_s.
- Inference outputs: `nk_inference_summary_*.csv` and `nk_inference_samples_*.csv` for several models
  (`experimental`, `experimental_direct`, `experimental_final`, `cancer_flat`, `pair001`, …).
  Summary columns: pair_id, parameter, mean, std, median, q05, q95, prior_min, prior_max.
- MFPT comparison outputs: `mfpt_*.csv` and `mfpt_calibrated_comparison.csv`.

## Checkpoints (`NN/`)

Each checkpoint is a `posterior_flat_<field>.pt` file (git-ignored) with a `.json` twin that has the same
metadata minus the weights (tracked). Keys: `flow_state_dict`, `theta_min`, `theta_max`, `input_length`,
`model`, `density_estimator`, `field_type`, `sim_cfg`.

| folder | field_type | input | density | key settings (from the JSON) | notes |
|---|---|---|---|---|---|
| `NN/multitarget_summary/` | multi_target_cancer | 57 (summary) | maf | physical_length, wrapped, 200k sims, 30 epochs (metadata), device cuda | **no `density_estimator` key**: older script version. Validation files present |
| `NN/multitarget_summary_400/` | multi_target_cancer | 57 (summary) | nsf | T_max 399 (sequence 400), 50k sims, 40 epochs | longer trajectories |
| `NN/multitarget/` | multi_target_cancer | 165 (raw) | maf | `target_L_mode` direct, turn bias not recorded, 200k sims, 25 epochs | used as "new" model in `data/single_target_comparison.json` |
| `NN/multitarget_physical/` | multi_target_cancer | 165 (raw) | maf | physical_length, wrapped, 200k sims, 25 epochs | |
| `NN/experimental_final/` | experimental_cancer | 150 (50 × x, y, t) | maf | direct, prior `s` in [0.01, 3], `T_max` 50, `theta_init` 0 | **no `observation_sampling` key** (older). Used by the readme inference example and as the legacy model in the comparison |
| `NN/experimental/` | experimental_cancer | 150 | maf | prior `target_L` [4, 8] and `s` up to 0.5 | older |
| `NN/experimental_direct/` | experimental_cancer | 150 | maf | direct, `s` up to 0.5 | older |
| `NN/cancer/` | cancer | 1200 (400 × 3) | maf | `T_max` 400, `s = 0.01` fixed, `target_L` [4, 8] | older single-target |
| `NN/posterior_trans.*` | (not recorded) | 300 (100 × 3) | transformer | prior kappa [1, 8], d_tau [0.01, 0.15] | transformer; default of `infer_nk_trajectory.py` |

None of the checkpoint metadata files contains an `observation_sampling` key. Every saved experimental
checkpoint therefore predates the current `train_experimental_model.py`, which writes that key.

## Validation and comparison reports (tracked)

- `NN/multitarget_summary/posterior_flat_multi_target_cancer.validation.json`: 500 scenes, 512 draws, 90 %
  intervals. Values are in `06`.
- `NN/multitarget_summary/single_target_validation.json`: one-target subset.
- `data/single_target_comparison.json`: legacy versus multi-target checkpoint on shared single-target scenes.
  Values are in `06`.
- `data/accuracy_results.csv`, `data/mfpt_results.csv`: from the older single-target runs. Git-ignored.
  Provenance not recorded.
- `data/accuracy_plot_*.pdf`: plots (tracked).

## Logs and plots (git-ignored)

- `sbi-logs/NPE_C/*/events.out.tfevents.*`: TensorBoard event files from sbi training, 2026-11-16 to
  2026-11-21. Not mapped to specific checkpoints. The folder name is sbi's default for the `NPE` class.
- `plot/experimental/*.png`: overlay and panel plots. Git-ignored (`/plot/*` except `.gitkeep`).

## Analysis outputs added on 2026-11-29

- `manuscript/crb_results.json`: output of `manuscript/crb_analysis.py`. See `09`.
