# 03 Code map

> Agent note: may be wrong or outdated; check the source and edit freely. Last checked: 2026-12-01.

Run everything from the repository root. Modules in folders run as `python -m folder.module`.

| file | role |
|---|---|
| `simulator_trajectory.py` | The walk, the fields, first passage times, field plot |
| `multitarget_model.py` | Scenes with 1–5 targets: `simulate_scene` (one full path), `encode_observation` (raw, 165 numbers), `encode_summary` (57 statistics), `simulate_dataset` (parallel) |
| `train_multitarget_model.py` | Trains the main posterior with sbi |
| `information_limits.py` | Exact floor of the turns (one NK cell, and scenes of several cells), Cramér–Rao bound, and what the speed adds (`09`) |
| `plot_inferred_vs_true.py` | Figures of inferred against true values for every network, with the exact floor, and 90 % intervals |
| `speed_artifact.py` | Shows that noise-free walks reveal `target_L` to a network that resolves tiny speed differences (`09`) |
| `gnn_model.py` | Scene GNN: graph embedding of a scene with one NK cell, the input of an sbi flow (`10`) |
| `train_gnn_comparison.py`, `run_gnn_comparison.sh` | Trains the scene GNN and the summary network (both with an NSF flow) and scores both against the exact floor |
| `cell_scene.py` | Scenes with several NK cells and targets, each with its own parameters |
| `cell_graph.py` | Cell graph: nodes are cells, one posterior histogram per parameter and cell (`10`) |
| `train_cell_graph.py`, `run_cell_graph.sh` | Trains it and compares it with the exact floor |
| `resumable.py` | Training loop that saves after every epoch and resumes (used by both trainers above), data caches, train/validation split |
| `posterior_scoring.py` | The one place that scores a flow on scenes with known parameters |
| `restartNetwork.py` | Saves and loads checkpoints (strictly: a mismatch is an error) |
| `manuscript/` | `methodology.tex`, and `make_tables.py`, which writes its numbers from the result files |
| `exp_postprocessing/experimental_trajectories.py` | ND2 → detections → tracks → NK/target labels |
| `exp_postprocessing/check_tracks.py` | Do measured tracks look like the model? Run before any inference |
| `exp_postprocessing/select_single_target_pairs.py` | One-NK/one-target pairs |
| `exp_postprocessing/prepare_nk_observations.py`, `prepare_experimental_model_data.py` | Coordinates and resampling for inference |
| `exp_postprocessing/infer_nk_trajectory.py`, `infer_multitarget_trajectory.py` | Inference for measured tracks |
| `exp_postprocessing/compare_experimental_mfpt.py` | Simulated against observed first passage |
| `exp_postprocessing/plot_nk_observations.py` | Track plots |
| `test/validate_multitarget.py` | RMSE and coverage of one multi-target checkpoint |
| `test/compare_single_target_models.py` | Old single-target against raw multi-target checkpoint |
| `test/test_*.py` | Test suite: `python -m pytest test` (about 6 minutes) |

**Older single-target code**, kept because checkpoints exist: `myNPE.py`, `simulator.py`, `posterior_evaluation.py`,
`train_experimental_model.py`. The multi-target trainer covers one target, so new work does not need them.
