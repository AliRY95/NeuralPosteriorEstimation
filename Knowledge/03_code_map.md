# 03 Code map

> Agent note: written by an AI agent on 2026-11-29 from reading the sources. Line numbers are as of that date.
> Last checked: 2026-11-29.

All modules live at the repository root unless a folder is named. Run commands from the repository root
(the folder that holds `multitarget_model.py`) and use `python -m <module>` where the module is in a package.

## Core simulator (tracked in git before the 2026-11-29 commit)

| file | role | key functions / lines |
|---|---|---|
| `simulator_trajectory.py` | Walker, field, gradients, first-passage analysis, plots | `Target` (16), `_cancer_parameter` (55), `Trajectory` (76), `cancer_field` (128), `cancer_fields_gradient` (176), `simulate_codling_walk` (199), `simulate_population` (321), `first_target_passage_time` (374), `cancer_stopping_radius` (435), `mean_first_passage_time` (450) |
| `simulator.py` | Thin wrapper that returns `(N, T, 3)` tensors for the single-target trainers | `simulator_trajectory` (27) |
| `restartNetwork.py` | Save and load of posterior checkpoints (flattened and transformer) | `save_posterior_flattened` (56), `load_posterior_flattened` (29), `save_posterior_transformer` (188), `load_posterior_transformer` (93) |
| `myNPE.py` | Older single-target trainer (linear or cancer field). Imports `test.posterior_test` | `main` (22). Defaults: `-n 10000 -e 200 -f linear`, transformer off (`-t` turns it on) |

## Multi-target model (committed as `ed3749a`)

| file | role | key functions / lines |
|---|---|---|
| `multitarget_model.py` | Shared encoders and parallel simulator for 1–5 targets | constants (14–20: `SEQUENCE_LENGTH=50`, `MAX_TARGETS=5`, `SUMMARY_INPUT_LENGTH=57`), `encode_observation` (75, raw 165), `encode_summary` (105, 57), `simulate_dataset` (306) |
| `train_multitarget_model.py` | Trains the 4-parameter NPE on simulated scenes | `make_dataset` (31), `main` (60). Defaults: `--n-sim 200000 --n-validation 2000 --radius-um 80 --target-L-mode physical_length --turn-bias-mode wrapped --feature-mode summary --density-estimator nsf --sequence-length 50 --max-epochs 25 --patience 5 --batch-size 512 --device cpu` |
| `train_experimental_model.py` | Trains the experimental-style NPE (150-dimensional target-centred input) | `simulate_batch` (19), `main` (46). Defaults `--n-sim 2000 --save NN/experimental`. Writes `observation_sampling` in its config (current code only) |

## Experimental pipeline (`exp_postprocessing/`, committed)

| module | role | key lines / defaults |
|---|---|---|
| `experimental_trajectories.py` | ND2 → detections → tracks → NK/target label | `detect_objects` (46; Gaussian σ 1.2, threshold median + 4 robust SD, area 8–2000 px), `link_detections` (85; max 40 px, max gap 1 frame, min track 5), `classify_tracks` (142; most mobile fraction `--nk-fraction 0.5` = NK), `main` (283) |
| `select_single_target_pairs.py` | Picks one-NK/one-target pairs | `find_pairs` (89). Defaults: `--radius-um 20 --min-shared-frames 20`, three fractions `0.8` |
| `prepare_nk_observations.py` | Moves a selected pair to the fixed simulator target at (1.0001, 1.0001) and rotates it | `transform_pair` (21). Defaults: `--target-x 1.0001 --target-y 1.0001 --initial-angle-deg -45` |
| `plot_nk_observations.py` | Overlay and panel plots of translated NK tracks | `plot_trajectories` (12). Default output `plot/experimental` |
| `prepare_experimental_model_data.py` | Target-centred, rotated, resampled to 50 frames | `transform_pair` (12). Default `--window 50` |
| `infer_nk_trajectory.py` | Inference for each pair with a flattened or transformer checkpoint | `load_observation` (17), `infer` (71), `main` (150). **Default checkpoint `NN/posterior_trans.pt`** (transformer), so pass `--checkpoint` |
| `infer_multitarget_trajectory.py` | Inference for one NK trajectory plus known target positions | `load_scene` (24), `infer` (57), `main` (119). Requires `--trajectory` and `--targets` |
| `compare_experimental_mfpt.py` | Simulated versus observed MFPT per pair | `main` (14) |

## Tests and validation (`test/`, committed)

| module | role |
|---|---|
| `posterior_test.py` | `eval_accuracy_trajectory` (12): synthetic accuracy and MFPT evaluation. Imported by `myNPE.py` |
| `validate_multitarget.py` | Coverage and RMSE on fresh scenes. Defaults `--checkpoint NN/multitarget_summary/posterior_flat_multi_target_cancer.pt --scenes 300 --draws 512 --seed 3000999 --workers 4`. `--target-count 1..5` restricts scenes |
| `compare_single_target_models.py` | Legacy single-target versus multi-target checkpoint on the same single-target scenes. Checkpoints are hard-coded (`NN/experimental_final`, `NN/multitarget`) |
| `test_mfpt.py` | MFPT check for a transformer posterior |
| `test_*.py` | Unit and command-line tests: simulator (`test_simulator_trajectory`, `test_simulator_batch_rng`), multi-target encoders (`test_multitarget_model`), experimental pipeline (`test_experimental_trajectories`, `test_select_single_target_pairs`, `test_prepare_*`, `test_infer_nk_trajectory`, `test_plot_nk_observations`, `test_train_experimental_model`), output paths (`test_output_directories`), command-line smoke tests (`test_module_commands`) |

Run tests with `python -m pytest test` from the repository root. **They were not run during the 2026-11-29 scan.**

## Analysis (added 2026-11-29)

| file | role |
|---|---|
| `manuscript/crb_analysis.py` | Fisher-information benchmark for the summary-based NPE and for an idealised turn-resolved model. Writes `manuscript/crb_results.json`. See `09` |

## Other files

- `readme.md`: the project readme (command examples and model notes). Modified before the 2026-11-29 commit.
- `pyproject.toml`: ruff settings (line length 100, Python 3.12 target, rules E F I B UP SIM) and pytest `pythonpath = ["."]`.
- `.pre-commit-config.yaml`: ruff v0.6.8 hooks (`ruff --fix`, `ruff-format`). Excludes `myEnv/`, `sbi/`, `Papers/`.
- `.vscode/` (in the parent folder, not here): see `08`.
- `.gitignore`: ignores `*.pt`, `experimental_data/`, `sbi-logs/`, `data/*.csv`, `plot/*` except `.gitkeep`, caches.
