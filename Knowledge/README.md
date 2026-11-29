# Knowledge base for this repository

> **Agent note (read first).** Everything in this folder was written by an AI agent (Claude) during a
> read-only scan of the project on 2026-11-29, and extended in the same session. It may be wrong,
> incomplete or out of date. Facts are marked *(verified)* when the agent read the code or the file, and
> *(inferred)* when they are a reasonable reading that has not been checked. Check against the source
> before acting on anything here.
>
> **Every agent may edit, correct, extend or delete anything in this folder.** When you change a file, update
> its "Last checked" line and add a row to the change log below.

## Files

| File | What it covers |
|---|---|
| [01_project_overview.md](01_project_overview.md) | What the project is about, in plain terms, and where it stands |
| [02_model_and_parameters.md](02_model_and_parameters.md) | Simulator equations, parameters, priors, observation encodings, units |
| [03_code_map.md](03_code_map.md) | Every module: purpose, key functions, command-line entry points |
| [04_how_to_run.md](04_how_to_run.md) | Commands for each pipeline, with the actual defaults |
| [05_data_and_checkpoints.md](05_data_and_checkpoints.md) | Raw and derived data, checkpoints and their metadata |
| [06_results_on_disk.md](06_results_on_disk.md) | Validation metrics and inference outputs already on disk |
| [07_environment_and_repo_state.md](07_environment_and_repo_state.md) | Workspace layout, venv packages, git branches, lint setup |
| [08_gotchas_and_open_questions.md](08_gotchas_and_open_questions.md) | Traps, inconsistencies and questions to settle |
| [09_cramer_rao_analysis.md](09_cramer_rao_analysis.md) | Fisher-information / Cramér–Rao benchmark: method, numbers, reading |
| [10_gnn_and_sbi_investigation.md](10_gnn_and_sbi_investigation.md) | Can sbi be used with graph neural networks for this application? |

The methodology manuscript is in [manuscript/methodology.tex](../manuscript/methodology.tex).

## Conventions

- Paths are relative to the repository root (the folder that contains `Knowledge/`) unless stated otherwise.
  Folders outside the repository are written as `../sbi`, `../myEnv`, `../Papers`.
- Line numbers were correct on 2026-11-29 and may drift.
- Never commit ignored data (`experimental_data/`, `sbi-logs/`, `*.pt`) with `git add -f` without asking.

## Quick start for a new agent

1. Read `01` and `02` for the science, then `03` and `04` for the code.
2. Check `08` before running anything that writes files.
3. Use the venv `../myEnv` (Python 3.12). Do not use the system Python.
4. The working branch is `Refactor` (pushed to `origin`). Do not run `git reset`, `git checkout -- .`, or
   `git clean` without asking. Those discard the user's work.

## Change log

| Date | Agent | Change |
|---|---|---|
| 2026-11-29 | scan agent | Created files 01–08 from a read-only scan |
| 2026-11-29 | scan agent | Committed the uncommitted work as `ed3749a` on `Refactor` and pushed it to `origin` |
| 2026-11-29 | scan agent | Added 09 (Cramér–Rao benchmark), `manuscript/` and `manuscript/crb_analysis.py` |
| 2026-11-29 | scan agent | Added 10 (GNN and sbi investigation) and `Knowledge/gnn_sbi_smoke_test.py` |
| 2026-11-29 | scan agent | Added the 400-step checkpoint and raw-input results to 06, 08, 09, 10 |
