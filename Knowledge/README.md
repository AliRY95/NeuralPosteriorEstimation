# Knowledge base for this repository

> **Agent note (read first).** These notes were written by AI agents. They may be wrong, incomplete or out of date: earlier versions
> contained several confident errors. Check the source before relying on anything here.
>
> **Every agent may edit, correct, extend or delete anything in this folder.** When you find an error, rewrite the text so that it is
> right, rather than adding a correction next to it. Update "Last checked" and the change log.

| file | what it covers |
|---|---|
| [01_project_overview.md](01_project_overview.md) | What the project is and where it stands |
| [02_model_and_parameters.md](02_model_and_parameters.md) | Simulator, parameters, priors, encodings |
| [03_code_map.md](03_code_map.md) | What every file does |
| [04_how_to_run.md](04_how_to_run.md) | Commands |
| [05_data_and_checkpoints.md](05_data_and_checkpoints.md) | Data, checkpoints, and which of them are invalid |
| [06_results_on_disk.md](06_results_on_disk.md) | Accuracy of the existing checkpoints |
| [07_environment_and_repo_state.md](07_environment_and_repo_state.md) | Environment, papers, git, tools |
| [08_gotchas_and_open_questions.md](08_gotchas_and_open_questions.md) | Fixed bugs and what they invalidate, open choices, traps |
| [09_information_limits.md](09_information_limits.md) | Exact floor and Cramér–Rao bound |
| [10_gnn_and_sbi_investigation.md](10_gnn_and_sbi_investigation.md) | Graph networks: scene GNN and cell graph, how they differ, results |

Paths are relative to the repository root. Folders outside it are written as `../sbi`, `../myEnv`, `../Papers`.
Do not discard uncommitted work (`git reset`, `git checkout -- .`, `git clean`) or add git-ignored files without asking.

## Change log

| date | change |
|---|---|
| 2026-11-29 | Notes created from a scan of the project |
| 2026-11-29 | All notes rewritten: wrong Cramér–Rao conclusions removed, bugs and their reach recorded (08), exact limits (09), graph network (10) |
| 2026-11-29 | Experimental files regenerated; tracks found incompatible with the model (08); cell graph built (10) |
| 2026-11-29 | Seed 1 of the graph comparison evaluated (10); "close to the floor" claims replaced by the learned share (01, 09); variant without `s` added |
| 2026-11-29 | Position noise of 1 % added to training and test walks at the user's request (10); floor claims corrected (09); cell-graph results (10) |
| 2026-11-29 | User's scope recorded (01): simulated data only. Cell-graph test scenes now come from the training generator; wrong claim about the old checkpoint's simulations corrected |
| 2026-11-29 | Plots of inferred against true values added (`plot_inferred_vs_true.py`, 06) |
| 2026-11-29 | Attraction in the simulator does not depend on the distance: quantified, options listed (08) |
| 2026-11-30 | Noisy cell graph (two seeds) and the comparison without `s` evaluated: the graph embedding learns `target_L` only if `s` is not an output (10) |
| 2026-12-01 | Notes brought up to date: the two graph networks compared and named (10), current results (01), open decisions and new traps (08), noise statements (02, 08, 09), trained networks and caches (05), run times (03, 04). Cell-graph floors from the old test scenes and a rounded share corrected (10) |
