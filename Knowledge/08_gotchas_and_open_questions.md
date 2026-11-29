# 08 Gotchas and open questions

> Agent note: written by an AI agent on 2026-11-29. Each item is tagged *(verified)* when the agent checked it in
> the code or files, and *(hypothesis)* when it is a guess to test. Last checked: 2026-11-29.

## Traps that cost time or produce wrong numbers

1. **The default checkpoint of `infer_nk_trajectory.py` is the transformer.** `--checkpoint` defaults to
   `NN/posterior_trans.pt` *(verified, line 152)*. Always pass the experimental checkpoint explicitly.
2. **Every experimental checkpoint predates the t = 0 sampling fix.** None of the metadata files has an
   `observation_sampling` key *(verified)*. The inference script warns about this. The code's own message says
   retraining is recommended. The readme's example still uses `NN/experimental_final`.
3. **The multi-target summary checkpoint is not reproducible with the current defaults.** `NN/multitarget_summary`
   was trained with MAF for 30 epochs and has no `density_estimator` key *(verified)*. The current defaults are NSF
   and 25 epochs. Add `--density-estimator maf --max-epochs 30` to reproduce it.
4. **Simulated data are noise-free.** Positions and times are exact. The reported RMSE for `s` (about 0.006) reflects
   that. Experimental data have localisation noise (about 0.8 µm pixels) and frame timing error. Posteriors fitted
   to noise-free data may not transfer to the experiment. Add noise to training before trusting experimental posteriors
   *(verified: no noise in `simulate_codling_walk`)*.
5. **The one-target decay length is not identifiable from the direction data.** For a single target the chemotactic
   direction does not depend on `target_L` *(derived, see `02` and `09`)*. The only dependence is through the speed
   factor, which is about 1 to within 1e-5. The one-target coverage of `target_L` is 0.67 *(verified, `06`)*. Treat
   single-target `target_L` posteriors as prior-driven.
6. **Units are mixed.** The multi-target radius "80 µm" is used directly as simulator units. The experimental trainer feeds
   observed micrometre distances in as simulator units. The MFPT comparison uses a separate scale of about 15 µm per
   simulator unit for pair 001 *(verified in code and file)*. These conventions are not reconciled.
7. **The NK/target labels are a guess.** The top 50 % of tracks by mobility are called NK *(verified)*. Everything
   downstream depends on this. Nothing in the data validates it.
8. **Only one recording was paired.** `pairs/` contains the pairs from `Donor_1_01_No_Treatment_1` only *(verified)*.
   The radius statistic in the readme (811 observations) used all three recordings.
9. **Mixed turning conventions.** The simulator default turn mode is `legacy` (no angle wrapping). The multi-target
   trainer uses `wrapped`. The experimental trainer does not set the mode, so it uses `legacy` *(verified)*.
   Check `turn_bias_mode` when comparing models.
10. **`lambda` default.** The simulator default is `lambda = 0.5`. Trained configs set `lambda_ = 1.0`
    *(verified)*. A new config must set it explicitly.
11. **Production code imports the test package.** `myNPE.py` imports `test.posterior_test` *(verified)*.
12. **Tests were not run during the scan.** Their status is unknown.
13. **`myNPE.py` writes relative to the working directory.** The VS Code launch configuration runs it with `-s NN/`.
    VS Code usually starts in the workspace folder, which is the parent of `code/`, so the output may go to `../NN/`
    *(hypothesis; check the launch configuration)*. Add `"cwd": "${workspaceFolder}/code"` to test this.
14. **Possible underflow in direct mode.** `K1` underflows near argument 700–745. In direct mode with `p` near 80 and
   distances near 80, the chemotactic gradient could become zero and turn the bias off *(hypothesis, not tested)*.
15. **Formatter versions differ.** The pre-commit ruff (v0.6.8) and the venv ruff (0.14.7) differ *(verified)*.
16. **Provenance is unknown for `data/accuracy_results.csv`, `data/mfpt_results.csv` and the older checkpoints.**

## Added 2026-11-29

17. **The number of turns per observation is a modelling assumption.** Trained walks turn at rate `lambda = 1` per time
    unit over a fixed window (`T = 49` or `50` for the 50-step models, `T = 399` for `multitarget_summary_400`). The
    experimental windows are normalised in time, so each one is assumed to contain about 50 turns. Information about the
    turning parameters grows with the number of turns (`09`, `10`). If the real NK turns less often per frame, the information
    per window is smaller and the posteriors are too narrow. Estimate the turning rate per frame before reading experimental
    posteriors as absolute *(agent reading; `lambda` and the windows are verified in the training configs)*.

## Open questions (from the readme, plus the agent's list)

- Choose one spatial convention: simulator units, micrometres, or a calibrated scale.
- Calibrate time. The frame interval is about 180 s and the simulator's time is normalised. The readme says the
  experimental durations need calibration.
- Validate the NK/target labels, for example with the staining protocol. The readme says the protocol is unknown.
- Decide whether `target_L` should be inferred at all with these data. The answer depends on the Cramér–Rao
  analysis in `09`.
- Add a measurement-noise model to the simulator and retrain. Then recompute the bounds with the noise model.
- Calibrate the posterior. One-target intervals for `target_L` and `d_tau` are under-covering. Use simulation-based
  calibration or TARP checks, both available in `../sbi`.
- The readme says multi-target scenes may help identify the decay length. Check this with the Fisher benchmark in `09`.
