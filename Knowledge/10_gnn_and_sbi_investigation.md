# 10 Graph networks for this problem

> Agent note: may be wrong or outdated; check the source and edit freely. Last checked: 2026-12-01.

## The two graph networks (2026-12-01)

Both are graph neural networks, and both get the same features (`walk_features` in `gnn_model.py`): for every inner recorded point of an NK
walk, the step lengths and the turn, and for every target its distance and its bearing relative to the incoming and outgoing heading.
"GNN" alone is ambiguous. In the rest of this note, "graph" and "graph embedding" (the manuscript's word) mean the scene GNN.

| | scene GNN (`gnn_model.py`) | cell graph (`cell_graph.py`) |
|---|---|---|
| scene | 1 NK cell at the centre of a disk of 1–5 targets | 1–6 NK cells and 1–5 targets, anywhere in the disk |
| unknowns | one `kappa`, one `d_tau` and one `target_L` shared by all targets (`s` optional) | `kappa`, `d_tau` per NK cell, `L` per target; `s` is measured |
| nodes | the 48 inner recorded points of the walk | the cells: an NK cell keeps its 48 points, a target has a state |
| messages | targets → points, and along the walk | the same, plus points → targets (all tracks added up), two rounds |
| output | 64 learned numbers, plus the longest step and its log → NSF flow (sbi) → joint posterior | a histogram of 32 bins per parameter and cell, no sbi |
| correlations between parameters | represented | not represented (for example between the lengths of two targets) |
| training | 200,000 walks, 60 epochs, about 95 minutes | 40,000 scenes (about 140,000 tracks), 25 epochs, about 48 minutes |
| trainable parameters | 241,529 without `s`, of which 128,037 in the embedding | 223,400 |

With 1 % position noise (RMSE, excess over the floor, learned share):

| | kappa | d_tau | target_L, 2–5 targets |
|---|---|---|---|
| summaries, one NK cell (2 seeds) | 0.450 (+20 %, 90 %) | 0.0505 (+7 %, 73 %) | 22.1 (+5 %, 39 %) |
| scene GNN with `s` (2 seeds) | 0.451 (+20 %, 90 %) | 0.0506 (+7 %, 72 %) | 22.8 (+8 %, −3 %) |
| scene GNN without `s` (1 seed) | 0.449 (+19 %, 90 %) | 0.0500 (+6 %, 77 %) | 22.2 (+5 %, 35 %) |
| cell graph, all scenes (2 seeds) | 0.440 (+16 %, 92 %) | 0.0495 (+6 %, 76 %) | 21.2 (+6 %, 60 %) |

- **One NK cell:** use the summaries. The scene GNN without `s` is as accurate and takes nine times as long to train.
- **Several cells:** use the cell graph. Only it pools NK cells: with several targets its error of `L` falls from 22.1 with one NK cell
  (floor 21.7, learned share 48 %) to 19.6 with six (floor 17.7, 65 %).
- The cell-graph row is not a ranking. Its scenes differ (own `L` per target, NK cells start anywhere, several NK cells), and so do its test
  scenes and floors. Which difference explains its larger share of `L` has not been tested.
- The cell graph is trained and tested on 1–6 NK cells and 1–5 targets. The code runs on more (checked with 8 and 7), but its accuracy there
  is unknown.

## sbi and graph networks

sbi 0.25 has no graph code, and no graph library is installed. Neither is needed: `posterior_nn(..., embedding_net=...)` takes any
`nn.Module`, trained together with the flow. Pass `z_score_x="none"` for an embedding that needs raw coordinates or 0/1 flags.

## Scene GNN (`gnn_model.py`)

The NK–target graph unrolled in time. Parameters are outputs, never inputs.

- **Step nodes** (48): the NK cell at each interior recorded time. Features: lengths of the steps before and after relative to the
  longest step, their logarithms, cosine and sine of the turn, log of the longest step.
- **Edges**: every target to every step node. Features: bearing of the target relative to the incoming and outgoing heading (cos, sin),
  the change in its cosine, and distance as `exp(-r/l)` for l in 2, 8, 25, 70, `log(1+r)`, and `r/80`.
- **Target messages**: sum, attention average, and four averages of target directions with distance-only weights. The last has the
  form of the simulator's gradient direction, a sum over targets weighted by `K1(r_i/L)`.
- **Time messages**: three residual convolutions along the walk. **Readout**: mean, spread, maximum, layer normalisation, plus the
  longest step and its logarithm unchanged.
- Invariant to rotation, translation and target order by construction. Mirror images are added in training.

Normalising the output was essential: in a test of 1500 updates `kappa` was not learned without it (RMSE 0.87, as if guessing) and was
with it (0.49). Dividing lengths by the longest step follows from the scaling of the problem; a short test of it was inconclusive.

## Cell graph (`cell_graph.py`, the user's idea)

Nodes = cells. Every parameter belongs to one kind of cell: `kappa`, `d_tau` and `s` to NK cells, `L` to targets.

- **Parameters are node outputs**, because they are what we want to know. An NK node gets its track and returns posteriors of its `kappa` and
  `d_tau`. A target node gets its position and returns a posterior of its own `L`.
- **Edges carry distance and bearing, for every time step.** The gradient depends on the unknown `L`, so it cannot be an input. The
  information is in how each turn relates to where the targets are at that moment, so a track must not be compressed first.
- **Messages:** targets → steps (sum, and direction averages with learned weights), along the track, steps → targets (evidence of all
  tracks added up). Two rounds.
- **Speed** is measured, not inferred: the longest step equals it, and all step lengths are divided by it. With 1 % position noise the longest
  step measures it to 2.7 %. If it matters, infer it with a network of its own rather than next to the others (see the run without `s`).
- **Outputs** are histograms with 32 bins over the prior range. sbi cannot express this (it needs a fixed number of parameters), so training
  uses `resumable.py`.

Simulator: `cell_scene.py` (1–6 NK cells, 1–5 targets, each cell with its own parameters, `s >= 0.3`). Each target can have its own `L` in
`simulator_trajectory.py`. The direction is then weighted by `K1(r/L)/L`.

Exact floor (`exact_cell_posterior`), walks of 50 samples: pooling NK cells pays. With 2–5 targets the floor of `L` falls from 21.7 (one NK cell)
to 17.7 (six), against a prior SD of 22.8. With one target the turns contain nothing about `L`, however many NK cells there are. These floors use
the turns only (`09`).

## Result: scene GNN against summaries, noise-free (one seed, 5000 test scenes)

Same walks, split, flow (NSF), batch size and schedule; only the encoding differs. Test scenes come from the training generator with another
seed. Checked: no shared walk, equal counts, and every parameter and summary has the same distribution (smallest KS p = 0.09).
 Numbers, with the tables, are in
[methodology.tex](../manuscript/methodology.tex) and `data/gnn_comparison.json`. Learned share = how much of the reduction in variance that
the exact floor allows the network achieves (0 % = guessing the prior mean, 100 % = the floor).

| | kappa | d_tau | target_L, 2–5 targets | s |
|---|---|---|---|---|
| summaries, NSF: RMSE | 0.446 | 0.0505 | 22.1 | 0.0014 |
| graph, NSF: RMSE | 0.458 | 0.0512 | 22.8 | 0.0003 |
| exact floor | 0.377 | 0.0473 | 21.1 | — |
| summaries: learned share | 90 % | 73 % | 38 % | |
| graph: learned share | 89 % | 66 % | −1 % | |
| graph / summaries, 95 % interval | 1.025 [1.016, 1.034] | 1.015 [1.009, 1.022] | 1.029 [1.022, 1.037] | 0.202 |

- **With `s` among its outputs, the graph embedding is not better for any parameter that matters**, and it learns nothing about `target_L`. One
  target: `kappa` 3 % worse, `d_tau` and `target_L` equal. The intervals come from resampling test scenes; with one seed the spread between
  training runs is unknown.
- **Its only advantage is `s`** (five times more precise), which is why its log probability is 1.56 nats higher: ln 5 = 1.6. `s` can be read off a
  noise-free walk, so this is worth nothing.
- `s` accounts for about 7.8 of the 9.0 nats by which the graph model beats the prior, so the loss is nearly all about `s`. Removing `s` from the
  outputs lets the graph embedding learn `target_L` (next results, on noisy walks), so the outputs are at fault and not the architecture.
- NSF on summaries is calibrated (89–90 %), and better than the existing MAF checkpoint (84 / 78 / 78 %). That checkpoint was trained on the same
  200,000 walks (seed 123, and its stored input means match ours), but with another split and schedule. They differ in more than the flow.
- The cell graph leaves `s` out (below).

Check before relying on this: `data/gnn_comparison.json` has `model_seeds`.

## Result: cell graph (noise-free, two seeds, 3000 test scenes of the training generator)

| | kappa | d_tau | target_L, 2–5 targets |
|---|---|---|---|
| network / floor (RMSE) | 0.436 / 0.379 | 0.0493 / 0.0466 | 21.2 / 20.0 |
| prior mean guess | 0.868 | 0.0578 | 22.8 |
| learned share | 92 % | 77 % | 60 % |
| coverage of 90 % intervals | 89 % | 90 % | 90 % |

- The two seeds agree to better than 1 %.
- Pooling works: the error of `L` falls from 22.1 (one NK cell, floor 21.7) to 19.6 (six, floor 17.7). One target: 22.4 against 22.4 for guessing.
- Test scenes were at first a hand-picked grid of cell counts. Now both come from one generator (`train_cell_graph.py`).
- All floors use the turns only (`09`). The cell graph does not use the speed artefact: with one target it learns nothing about `L`.

## Position noise (user's decision, 2026-11-29)

Training and test walks get Gaussian noise of 1 % of the distance covered per time unit (`position_noise = 0.01`, relative to each walker's `s`) on
every recorded coordinate, because noise-free walks reveal `target_L` (`09`). The noise has its own random stream: at every noise level the walk is
the same and the noise is the same up to its size. Default `--noise 0.01` in `train_gnn_comparison.py` and `train_cell_graph.py` (`--noise 0` gives
noise-free walks), and `--position-noise 0.01` in `train_multitarget_model.py`. Real localisation noise is probably 5–15 % of a step and absolute, not
relative: **not settled** (`08`).

- 0.1 % is already enough to remove the artefact: a small network with noise-free training finds `L` from one target at 6.8, at 0.1 % noise 22.7, guessing 22.9.
- **Networks trained without noise must be retrained.** On walks with 1 % noise (seed 1, 1000 scenes): the GNN's `kappa` error rises from 0.461 to 0.547, its `s`
  intervals contain the truth in 0 % of cases, the log probability falls from 4.0 to −41. The summary network: 0.447 to 0.462, `s` coverage 4 %, −18.
- Noise-free and noisy networks, caches and reports are kept in separate folders (`artifacts/gnn_comparison/noise_0.01/`, `data/*_noise0.01*.json`).

### Result: scene GNN against summaries, 1 % noise (two seeds, 5000 test scenes)

| | kappa | d_tau | target_L, 2–5 targets | s |
|---|---|---|---|---|
| summaries, NSF: RMSE | 0.450 | 0.0505 | 22.1 | 0.0045 |
| graph, NSF: RMSE | 0.451 | 0.0506 | 22.8 | 0.0033 |
| exact floor (noise-free turns) | 0.377 | 0.0473 | 21.1 | — |
| summaries: learned share | 90 % | 73 % | 39 % | |
| graph: learned share | 90 % | 72 % | −3 % | |
| graph / summaries, 95 % interval | 1.002 [0.994, 1.010] | 1.002 [0.996, 1.008] | 1.031 [1.024, 1.038] | 0.739 [0.712, 0.768] |

- **The graph embedding now equals the summaries for `kappa` and `d_tau`** (noise-free it was 2.5 % and 1.5 % worse) and still learns nothing about `target_L`.
  That changes when `s` is left out of the outputs (next result). Both networks are calibrated.
- Networks trained without noise and tested with it: `s` intervals contain the truth in 0 % (graph) and 3 % (summaries) of scenes, `kappa` error 0.539 (graph), 0.458 (summaries).
- Two seeds. They differ by at most 0.9 % (`kappa` of the graph) and the error of `target_L` (2–5 targets) is 22.80 for both seeds of the graph, so
  learning nothing is not an accident of one run. Files: `data/gnn_comparison_noise0.01.json`, figures in `plot/inferred_vs_true/` (git-ignored).

### Result: cell graph, 1 % noise (two seeds, 3000 test scenes)

| | kappa | d_tau | target_L, 2–5 targets |
|---|---|---|---|
| network: RMSE (noise-free in brackets) | 0.440 (0.436) | 0.0495 (0.0493) | 21.2 (21.2) |
| exact floor (noise-free turns) | 0.379 | 0.0466 | 20.0 |
| learned share | 92 % | 76 % | 60 % |
| coverage | 89 % | 90 % | 90 % |

- 1 % noise costs about 1 %, and the two seeds agree to 0.4 %. A likely reason for the robustness is that the cell graph does not infer `s` (not tested).
  Networks trained without noise: `kappa` 0.473 and coverage 85 % on noisy tracks, the other parameters nearly unchanged. Six NK cells: `L` 19.6, as noise-free.
- The longest step now measures the speed only to 2.7 % (median relative error). If the speed matters, infer it with a network of its own.

### Result: the same without `s` among the outputs (one seed, 1 % noise, 5000 test scenes)

`VARIANT=without_speed`: same walks, noise, test scenes, flow, batch size and schedule; three outputs instead of four. Brackets: with `s` (above, two seeds).

| | kappa | d_tau | target_L, 2–5 targets |
|---|---|---|---|
| summaries, NSF: RMSE | 0.453 (0.450) | 0.0504 (0.0505) | 22.1 (22.1) |
| graph, NSF: RMSE | 0.449 (0.451) | 0.0500 (0.0506) | 22.2 (22.8) |
| exact floor (noise-free turns) | 0.377 | 0.0473 | 21.1 |
| summaries: learned share | 89 % (90 %) | 73 % (73 %) | 37 % (39 %) |
| graph: learned share | 90 % (90 %) | 77 % (72 %) | 35 % (−3 %) |
| graph / summaries, all scenes, 95 % interval | 0.992 [0.982, 1.001] | 0.991 [0.984, 0.997] | 1.000 [0.997, 1.004] |

- **Without `s` the graph embedding equals the summaries for all three parameters** (about 1 % better for `d_tau`, the only difference outside the uncertainty
  of the test set). With `s` it learned nothing about `target_L`, noise-free and noisy. So **the outputs stop it, not the architecture**.
- The mechanism is open. Its log probability is 6.6 nats above the prior's with `s` and 0.8 without, so the loss with `s` is nearly all about `s`. With `s`
  the best epoch is the last of 60 (the step size has then decayed to zero), so it may also have needed a longer schedule.
- **Use:** leave `s` out of the outputs of a scene network, and measure it from the walk or infer it with a network of its own. The cell graph does that.
  With one NK cell the graph embedding has no advantage: the summaries train in 11 minutes, it takes 95.
- Without `s` both networks overfit: the best epoch is 24 (graph) and 18 (summaries) of 60, and the training loss keeps falling (graph 2.89 at the end against 3.04 at
  its best validation epoch). More training simulations, or regularisation, might narrow the gap to the floor. Not tried.
- Coverage of 90 % intervals, all scenes: graph 90 / 88 / 90 %, summaries 89 / 89 / 90 % (`kappa`, `d_tau`, `target_L`). One seed, so the spread between training
  runs is unknown here. Files: `data/gnn_comparison_noise0.01_without_speed.json`.

### State (2026-12-01)

All runs are done and nothing is running. The frozen code copies of the November runs have been deleted; the trained networks are listed in `05`.
Possible next runs, none started: a second seed without `s`, more training simulations (the networks without `s` overfit), an ablation of the edge
features, and the changes to the model that the user is considering (`08`). Ask before starting any.
