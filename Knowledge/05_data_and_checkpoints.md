# 05 Data and checkpoints

> Agent note: may be wrong or outdated; check the source and edit freely. Last checked: 2026-11-29.

## Experimental data (`experimental_data/`, git-ignored)

- Three ND2 files of 213 MB: `Donor_1_01_No_Treatment_1`, `Donor_1_02_No_Treatment_2`, `Donor_1_12_No_Treatment_3`. Each has 101 frames,
  three fluorescence channels (Cy5, Cy3, GFP) and brightfield, 512 × 512 pixels of 0.8 µm (from the file metadata), about 180 s
  per frame.
- **Regenerated on 2026-11-29** with correct labels: `cleaned/` (1355 tracks, `--min-track-length 8`; identical to before except the
  labels), `pairs/` (12 pairs, first recording, sharing 20–82 frames), `nk_observations_fixed_target.csv`,
  `experimental_model_data.csv`, and the plots in `plot/experimental/`.
- `backup_2026-11-29_before_label_fix/`: everything as it was before.
- `nk_inference_*.csv`, `mfpt_*.csv`: **old** results from the mislabelled pairs. Do not use (`08`).
- **The tracks do not resemble the model** (`08`), so nothing has been inferred from the new files.

## Checkpoints (`NN/`)

Weights (`*.pt`) are git-ignored; the `.json` twin has the settings. All were trained with sbi.

| folder | input | flow | settings | status |
|---|---|---|---|---|
| `multitarget_summary` | 57 summaries, 50 samples | MAF | 200k simulations, 30 epochs | intervals for `d_tau` and `target_L` too narrow (80 % and 76 % for nominal 90 %) |
| `multitarget_summary_400` | 57 summaries, 400 samples | NSF | 50k simulations, 40 epochs | calibrated; best checkpoint |
| `multitarget_physical` | raw 165, 50 samples | MAF | 200k, 25 epochs | flattened raw input without an embedding; poor `kappa` and `s` |
| `multitarget` | raw 165, 50 samples | MAF | `direct` parameter, unwrapped turns | old conventions |
| `experimental_final`, `experimental`, `experimental_direct` | 150 (50 × x, y, t) | MAF | known initial heading, unwrapped turns, trained without the t = 0 sample | retrain (`08`) |
| `cancer` | 1200 | MAF | one random seed reused for every simulation | **invalid** |
| `posterior_trans` | transformer, 100 samples | MAF | two parameters, the prior of the linear field | field not recorded; not for cancer-field data |

## Result files (tracked)

- `data/information_limits.json`: exact floor and bound. `data/speed_information.json`: what the speed reveals about `target_L`.
  `data/speed_artifact.json`: a network that exploits it. `data/gnn_comparison.json`: graph against summaries, noise-free.
  `data/gnn_comparison_noise0.01.json` and `..._without_speed.json`: the same with position noise; the second leaves `s` out of the outputs.
  `data/cell_graph.json`: cell graph against the exact floor, noise-free, and `data/cell_graph_noise0.01.json` with noise.
- `data/single_target_comparison.json`: old single-target against raw multi-target checkpoint.
- `NN/*/*.validation.json`, `NN/*/single_target_validation.json`: RMSE and coverage (500 scenes).

`data/accuracy_results.csv` (git-ignored) is **invalid**: its `kappa` RMSE of 0.0145 is ten times below what any method can reach,
because the evaluation reused the training seed. `data/mfpt_results.csv` is of unknown origin.
