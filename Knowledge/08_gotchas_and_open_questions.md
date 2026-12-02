# 08 Gotchas and open questions

> Agent note: may be wrong or outdated; check the source and edit freely. Last checked: 2026-12-01.

## Decisions put to the user on 2026-11-30, not answered yet

1. **Fading attraction.** Should the turning bias fade where the gradient is weak (suggested: half strength at 2 decay lengths)? See
   "attracted at any distance" below.
2. **Speed near targets.** Constant speed (suggested for now) or a slow-down near targets?
3. **Edge features.** Test the cell graph without the distance, or without the direction, of the targets?
4. **Second seed without `s`** for the scene comparison (about 2 hours), to put an error bar on its share of `target_L`.
5. **Noise level.** Is 1 % of a step right? Real localisation error is probably 5–15 % of a step, and it does not scale with the speed.

If 1 or 2 is chosen: add it to the simulator as an option that is off by default (walks unchanged when off), then retrain everything.
Start no training before the user answers.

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
5. **Noise.** The walk itself has none. The recorded positions get Gaussian noise of 1 % of a step by default, relative to each cell's
   speed (`10`). Real localisation error is of the order of a 0.8 µm pixel, and absolute (decision 5 above).
6. **Placement radius.** 80 µm came from mislabelled tracks.
7. **Defaults differ.** `simulate_codling_walk` defaults to `lambda_ = 0.5`, `legacy` turning and the `legacy` length parameter. The trained
   models use 1.0, `wrapped` and `physical_length`. Set them explicitly.

## What the raw images suggest about cell types (2026-11-29, a guess)

Viewing composites of the raw ND2 frames: the large GFP cells (about 15–20 µm) hardly move for hours, some turn Cy5-positive over time, and small
Cy3 cells (about 7 µm) move among them and gather next to them late in the recording. That would make **Cy3 the NK cells, GFP the targets and Cy5
a death marker**. Nobody has confirmed it: ask for the staining protocol. The mobility labels (half of all tracks are NK) would then mix cell types,
so statements about "NK tracks" in this note, including "none of 326 looks like the model", are about a mixture and need redoing.

Do NK cells stop after touching a target? **These data cannot show it** (checked 2026-11-29):
- 131 of the close pairs of tracks in different channels are the same cell seen twice (median distance below 2 µm, steps correlated at 0.70), and
  green cells bleed into Cy3. Pairs more than 8 µm apart are uncorrelated.
- "Approach" events found by the tracker were artefacts when viewed: a stationary green cell, and a faint Cy3 track that jumps onto it.
- With jumps excluded: 42 real events against 55 in a mirrored null, change of speed −0.14 ± 0.19 against −0.02 ± 0.08: nothing.
- Re-detected small Cy3 cells (bleed-through removed): 81 tracks, 47 % of steps within localisation noise, speed near green cells the same as in the null.
  Removing bleed-through also removes the cells that touch a target.
Needed: the staining protocol, tracking with segmentation that separates touching cells, and more frames per minute than one per 180 s.

## The simulated cells are attracted at any distance (open, found 2026-11-29)

The turning rule uses the **direction** of the gradient and not its size. With the same random numbers, a walker 50 units from a target moves the
same way (to within 0.01) whether the gradient is 5e-26 (`L = 1`) or 2.5e-5 (`L = 80`). Real cells stop sensing where the gradient is too weak.

| | share of the 60,000 training scenes |
|---|---|
| start farther than 3 decay lengths from every target | 15 % (one target: 22 %, five: 11 %) |
| the same for `L` < 5 / 5–20 / > 20 | 96 % / 52 % / at most 2 % |
| cell never closer than 3 decay lengths during the walk | 6 % |
| mean response below 10 % if sensing faded, half at 1 / 2 / 3 decay lengths | 11 % / 7 % / 5 % |

- Network errors do not depend on the distance (kappa 0.44, d_tau 0.050 for near and far scenes), because the simulator attracts all cells alike. If
  sensing faded, far scenes would hold no information about `d_tau` (floor 0.059 for starts beyond 3 L, prior SD 0.0577).
- This rule is also why one target's turns say nothing about `L` (`09`). With a response `w = g / (g + g_half)` (half at 1–3 L) the floor of `L` with one target
  falls from 22.8 to 19–20, the floor of `d_tau` rises from 0.0466 to 0.051–0.055, and `kappa` is unchanged.
- Options: (a) a response that fades with the gradient (simulator change, everything retrained), (b) keep only scenes whose start is within a few
  decay lengths of a target, (c) leave it. The user has not decided (decision 1 above). The fix of the underflow bug above keeps the attraction alive at extreme distances, so
  it goes the wrong way physically; it matters only for `direct` mode.

## Traps

- **Suspending the laptop kills GPU runs** (Xid 31 on wake, then CUDA is unavailable). `sudo rmmod nvidia_uvm && sudo modprobe nvidia_uvm`
  usually restores it without a reboot (not tried here). CPU jobs just pause.
- **sbi's `train()` keeps no checkpoints.** `train_gnn_comparison.py` and `train_cell_graph.py` use the resumable loop of `resumable.py`.
- **Do not run heavy jobs next to a training run.** On this laptop a parallel job slowed training about six-fold (2026-11-29).
- **Caches are named by size only** (`artifacts/*/cache`). If the scene generator changes, delete the floor caches with the test sets (`05`).
- **Do not make `s` an output of a scene network next to the other parameters.** The scene GNN then learned nothing about `target_L` (`10`).
- **Custom embeddings** need `z_score_x="none"` if they use flags or raw coordinates. Do not pass `z_score_y`.
- **Unbiased bounds are not floors for posterior means.** Use `09`.
- **`.vscode/launch.json`** runs `myNPE.py -s NN/` from the workspace folder, so output may land in `../NN` (not tested).
- The pre-commit ruff (0.6.8) and the environment's (0.14.7) format differently.
