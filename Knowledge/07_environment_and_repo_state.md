# 07 Environment and repository state

> Agent note: written by an AI agent on 2026-11-29 from `git` and the file system. Last checked: 2026-11-29.
> Git state changes with every commit, so re-check with `git status` and `git log` before trusting it.

## Workspace layout (the folder that contains the repository)

| folder | what it is |
|---|---|
| `code/` | **This repository** (git). Python project, models, data outputs, tests, and now `Knowledge/` and `manuscript/` |
| `../myEnv/` | Python 3.12.3 virtual environment (created from `/usr/bin/python3`, not relocatable) |
| `../sbi/` | Git clone of the `sbi` library, version 0.25.0. Not used at run time by `code/`, which imports the copy in `myEnv` |
| `../Papers/` | Five reference PDFs (titles below) |
| `../.vscode/` | `settings.json` (ruff format on save, basic type checking) and `launch.json` (debug `code/myNPE.py` with `-n 10 -e 10 -s NN/`) |
| `../.pytest_cache/`, `../.ruff_cache/` | Caches created on 2026-11-10 at the workspace root |

The workspace root is not a git repository.

### Reference papers (`../Papers/`, titles from the PDF first pages)

1. `2305.17161v2.pdf`: "Flow Matching for Scalable Simulation-Based Inference" (Dax et al., 2023).
2. `2758_Preconditioned_Neural_Pos.pdf`: "Preconditioned Neural Posterior Estimation for Likelihood-free Inference" (Wang and Kelly, TMLR 2024).
3. `NIPS_2016_fast_free_inference_of_simulation_models_with_bayesian.pdf`: "Fast ε-free Inference of Simulation Models with Bayesian Conditional Density Estimation" (Papamakarios and Murray, NIPS 2016).
4. `NIPS_2017_flexible_statistical_inference_for_mechanistic_models.pdf`: "Flexible statistical inference for mechanistic models of neural dynamics" (Lueckmann et al., NIPS 2017).
5. `p3.pdf`: "Active Sequential Posterior Estimation for Sample-Efficient Simulation-Based Inference" (Griesemer et al., 2024).

*(inferred)* These are background for method choice. The code does not cite them.

## Python environment (`../myEnv`, verified from the `dist-info` folders)

Python 3.12.3. Installed: `sbi 0.25.0` (regular install, not editable), `torch 2.5.1`, `numpy 2.3.4`,
`scipy 1.16.3`, `pandas 2.3.3`, `nd2 0.12.0`, `matplotlib 3.10.7`, `pyro-ppl 1.9.1`, `arviz 0.22.0`,
`pytest 9.0.1`, `ruff 0.14.7`. `torch_geometric` is **not** installed (checked 2026-11-29; see `10`). `zuko 1.5.0` and `nflows 0.14` are installed as sbi's flow backends.

Activate with `source ../myEnv/bin/activate`.

## `sbi` clone (`../sbi`, verified)

- Version `0.25.0` (`sbi/__version__.py`). Latest commit in the log: `2c216c26 fix: do not save simulations in empirical prior (#1700)`.
- Two notebooks have uncommitted edits: `docs/how_to_guide/20_time_series_embedding.ipynb` and
  `docs/tutorials/00_getting_started.ipynb`. These are not our work. Leave them alone.

## Repository (`code/`, verified)

- Remote: `origin` on GitHub. The repository name is `NeuralPosteriorEstimation`.
- Branches before this session: local `Refactor`, `TargetCells`, `main`. Remote branches `main` and `TargetCells`.
- **2026-11-29:** the uncommitted work was committed as `ed3749a` ("Add multi-target model, experimental pipeline,
  tests and saved results") on top of `a4f6568` ("Multi Target Support"). The local branch `Refactor` was pushed to
  `origin/Refactor` (a new remote branch) and tracks it. Pushing to `main` or `develop` was not done.
- Local `main` is one commit behind `origin/main`. Local `TargetCells` is `f455f2a`, and its remote-tracking
  reference may be out of date. Run `git fetch` before comparing.
- Git-ignored and therefore not in the repository: `experimental_data/` (raw ND2 and derived CSVs), `sbi-logs/`,
  `*.pt` checkpoints, `data/*.csv`, `plot/*` except `.gitkeep`, caches.
- The committer identity is configured in the git config. Do not change it.

## Lint and formatting

- `pyproject.toml`: ruff, line length 100, target `py312`, rules `E F I B UP SIM`, double quotes.
- `.pre-commit-config.yaml`: ruff `v0.6.8` (`--fix`, `ruff-format`). The venv has `ruff 0.14.7`.
  Formatting can differ between the two versions. Use the pre-commit version when it matters.
- `pytest`: `pythonpath = ["."]` in `pyproject.toml`.

## Tooling for the manuscript (verified)

- `pdflatex` and `latexmk` are installed at `/usr/bin`.
- The machine has 16 CPU cores.
