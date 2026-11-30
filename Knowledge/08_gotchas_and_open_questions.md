# 08 Gotchas and open questions

> Agent note: may be wrong or outdated; check the source and edit freely. Last checked: 2026-11-29.

## Bugs fixed on 2026-11-29, and what they invalidate

Each has a regression test that fails on the old code.

| bug | effect | what is affected |
|---|---|---|
| NK/target labels were stored by track number, which restarts in every channel | 133 of 1355 tracks mislabelled; 59 % instead of 50 % labelled NK | all cleaned files, pairs (2 of 11 have no NK cell), experimental inferences, and the 80 µm placement radius (65.1 µm with correct labels) |
| In the linear field, rounding pushed the gradient past the slow-down threshold | walkers stood still in 198 of 199 steps | everything simulated in the linear field after 2025-12-14 |
| MFPT comparison multiplied by the camera interval in place of `duration_s / 50` | simulated seconds wrong by a factor of 0.62 to 2.38 | `simulated_*_s` columns of every `mfpt_experimental_*.csv` |
| Chemotaxis switched off where the gradient underflows | `direct` mode, beyond 79 units at p = 80 | a few simulated walks in the training sets of the experimental checkpoints |
| `shared_frames` in the pair manifest counted frames with any target | one of 11 entries wrong | manifest only |
| `infer_nk_trajectory` defaulted to a transformer for another field | wrong model if `--checkpoint` was omitted | now required |
| Checkpoints were loaded with `strict=False` | a mismatch would have been silent | none: all existing checkpoints load strictly |
| `z_score_y` passed to sbi's `posterior_nn` | it silently overrides `z_score_x` | none in the trained models (both were equal) |
| The plotted concentration had a dip at each target | plots only | old field plots |

The experimental files have been regenerated (`05`). The old inferences and first-passage comparisons have not, for the next reason.

## The measured tracks do not look like the model

`python -m exp_postprocessing.check_tracks experimental_data/cleaned/*.csv` compares tracks with simulated walks. Of 326 NK tracks with at least
20 frames, **none** lies in the range of the model:

| statistic | model, 1–99 % | NK tracks, 10 % / 50 % / 90 % |
|---|---|---|
| cosine between successive steps | 0.55 to 0.94 | −0.37 / −0.15 / 0.17 |
| coefficient of variation of the step length | 0.03 to 0.24 | 0.56 / 1.00 / 1.88 |
| exponent of the mean squared displacement | 1.36 to 1.93 | 0.12 / 0.59 / 1.39 |

- Opposed successive steps are the signature of localisation noise on a nearly still cell (median step 1.5 µm, two pixels).
- Steps above 8 µm make up 28 % of a track's path on average, and brightness and size change four times as much across them as otherwise.
  Many are probably links to a different cell (the linker allows 40 px, 32 µm, per frame).
- The pair rule selects NK cells that stay within 20 µm of one target, which favours still cells.
- Resampling 20–80 frames to 50 points adds straight segments that the cell never walked.

**Do not train or infer on these tracks.** First: better tracking (smaller linking distance, appearance in the cost, gap closing), a check
of the cell types, and a model with localisation noise and pauses, in units of camera frames. Re-run the check after each step.

## Modelling choices to settle

Points 1 to 3 concern the experimental data, which the user has put aside for now (2026-11-29, `01`). Raise them only when the user
returns to measured tracks.

1. **Labels are a guess**: the more mobile half of the tracks is called NK. Nothing validates this.
2. **Experimental trainer.** It assumes a known initial heading towards the target, unwrapped angles (`legacy` turning) and `p` in place
   of a length. The multi-target trainer avoids all three and covers one target.
3. **Pair selection.** The fractions are taken over every frame in which the NK sees any target, so a target with a short track scores
   low. Taking them over the shared frames would roughly double the pairs (11 → 24 with the old labels in the first recording).
4. **Turns per window.** Every window is mapped to 50 time units with one turn per unit. If the cells turn less often, posteriors are
   too narrow. Estimate the turning rate from the tracks.
5. **Noise.** The simulator has none. Localisation error is of the order of a 0.8 µm pixel.
6. **Placement radius.** 80 µm came from mislabelled tracks.
7. **Defaults differ.** `simulate_codling_walk` defaults to `lambda_ = 0.5`, `legacy` turning and the `legacy` length parameter. The trained
   models use 1.0, `wrapped` and `physical_length`. Set them explicitly.

## Traps

- **Suspending the laptop kills GPU runs** (Xid 31 on wake, then CUDA is unavailable). `sudo rmmod nvidia_uvm && sudo modprobe nvidia_uvm`
  usually restores it without a reboot (not tried here). CPU jobs just pause.
- **sbi's `train()` keeps no checkpoints.** `train_gnn_comparison.py` has its own resumable loop.
- **Custom embeddings** need `z_score_x="none"` if they use flags or raw coordinates. Do not pass `z_score_y`.
- **Unbiased bounds are not floors for posterior means.** Use `09`.
- **`.vscode/launch.json`** runs `myNPE.py -s NN/` from the workspace folder, so output may land in `../NN` (not tested).
- The pre-commit ruff (0.6.8) and the environment's (0.14.7) format differently.
