# 10 Graph neural networks with sbi: investigation

> Agent note: written by an AI agent on 2026-11-29 during the first investigation of this question. Evidence comes from
> the sbi package in `../myEnv` (version 0.25.0), from the sbi clone in `../sbi` (same version), from the smoke test
> `gnn_sbi_smoke_test.py` in this folder, and from the validation files under `NN/`. Last checked: 2026-11-29.

## Question

Can a graph neural network (GNN) be used with sbi for this application? The application is a walker plus a set
of targets, where the targets form a set and the walker's trajectory forms a chain.

## Short answer

- **sbi does not provide a GNN.** No graph or message-passing code exists in the sbi clone. The grep hits were unrelated
  (PyMC graphs, a variational-inference optimiser). No graph library is installed in `../myEnv` (no `torch_geometric`,
  `torch_scatter`, `torch_sparse`, `dgl`).
- **sbi does accept a GNN, because it takes any `nn.Module` as the embedding network.** `posterior_nn(model, z_score_x,
  z_score_y, hidden_features, num_transforms, num_bins, embedding_net, num_components, **kwargs)` (sbi 0.25,
  `sbi/neural_nets/factory.py`). The smoke test trains an NPE through a dense-adjacency GNN and samples from the posterior.
  It needs no extra graph library.
- **A GNN is unlikely to be the bottleneck.** The evidence below points to the amount of turning data and to the
  information in the observation, not to the encoder. The best case for a GNN is to reach the bound that the information
  already sets.

## What sbi 0.25 provides (verified in `../myEnv/lib/python3.12/site-packages/sbi`)

- Embedding networks in `sbi/neural_nets/embedding_nets/`: `FCEmbedding`, `CNNEmbedding`, `CausalCNNEmbedding`,
  `TransformerEmbedding` (already used by the repository), `ViTEmbeddings`, `SpectralConvEmbedding`, `LRUEmbedding`, and
  **`PermutationInvariantEmbedding`** (for unordered sets, such as the target set).
- Density estimators (`sbi/neural_nets/estimators/`): zuko-based flows (`ZukoFlow`, which backs `nsf` and `maf`), `nflows`
  flows, a mixed estimator, and `FlowMatchingEstimator`.
- Inference trainers (`sbi/inference/trainers/`): `snpe`, `snle`, `snre`, `abc`, and **`vfpe`** with `fmpe.py` (flow-matching
  posterior estimation) and `npse.py` (score-based). Flow matching is the subject of `../Papers/2305.17161v2.pdf`.
- Installed libraries behind the flows: `zuko 1.5.0`, `nflows 0.14`.

## Smoke test (`gnn_sbi_smoke_test.py`, run on 2026-11-29)

- Scene encoding: the raw 165-vector (50 NK nodes with `(x, y, t)`, then 5 target slots with `(x, y, present)`).
  Graph: NK nodes in a chain; each present target linked to every NK node and to the other present targets;
  absent targets isolated. Two rounds of mean-aggregating message passing, then pooling, then a readout.
- **Permutation invariance of the target slots:** the maximum change in the embedding was `0.00e+00`, in the untrained
  network, under a random permutation of the five target slots.
- **Training:** 2000 simulated scenes, 4 epochs on CPU, with `NPE` and `posterior_nn(model="maf", embedding_net=gnn)`.
  Sampling from the trained posterior works.
- **Not evaluated:** the accuracy of this model. Four epochs on 2000 scenes say nothing about performance. The test checks
  that the plumbing works, and nothing more.
- **Pitfall found:** use `z_score_x="none"`. The default z-scoring turns the 0/1 presence flags into other values and
  breaks the graph mask.

## Evidence that the encoder is not the bottleneck

Validation results already on disk (values from `NN/*/posterior_flat_multi_target_cancer.validation.json`):

| checkpoint | encoder | steps | κ RMSE | d_τ RMSE | L RMSE | s RMSE | coverage κ / d_τ / L / s |
|---|---|---|---|---|---|---|---|
| `multitarget_summary` | 57 summaries, MAF | 50 | 0.475 | 0.0501 | 22.8 | 0.0063 | 0.86 / 0.80 / 0.76 / 0.96 |
| `multitarget_physical` | raw 165, MAF | 50 | 0.781 | 0.0555 | 22.7 | 0.125 | 0.85 / 0.80 / 0.78 / 0.91 |
| `multitarget_summary_400` | 57 summaries, NSF | 400 | **0.201** | **0.0279** | 20.9 | 0.0036 | 0.88 / 0.90 / 0.89 / 0.95 |

- At 50 steps, the raw flattened input is far worse than the engineered summaries for κ (0.78 against 0.48) and for s (0.13
  against 0.006). A GNN on raw data has to learn the turning statistics that the summaries provide directly.
- Going from 50 to 400 steps helps much more than changing the encoder does. κ improves 2.4 times and d_τ 1.8 times.

Turning-record bounds (see `09`), scaled from 49 to 398 turns in proportion to the number of turns:

| parameter | bound at 400 steps (unbiased) | NPE at 400 steps | ratio |
|---|---|---|---|
| κ | 0.170 (Bayes 0.166) | 0.201 | 1.18 |
| d_τ | 0.0285 | 0.0279 | 0.98 |

*(agent reading)* The 400-step model is close to the turning-record bound for both κ and d_τ. This is consistent with the
limit being set by the turning information. The scaling is approximate: it assumes information grows linearly with the number
of turns, and the bound is for an idealised observation.

Single-target `target_L` at 400 steps: RMSE 22.9 against a prior SD of 22.8, and 90% coverage 0.898. That is what the theory
predicts for a parameter the direction data do not inform (`09`, Proposition 2). The 50-step model's overconfidence for
single-target `target_L` (coverage 0.67) is 0.84 at 400 steps in the per-count run and 0.90 in the dedicated one-target run.

## Assessment for our application

1. **Use a GNN only if the encoder is the constraint.** The evidence says the constraint is the number of turns in the
   observation. For κ and d_τ the 400-step model is already near the turning bound, so a GNN has little to gain there.
2. **Where a GNN could help:** `target_L` with several targets. The direction field depends on the relative weights of the
   targets (`09`, multi-target section), which is a graph-structured quantity. A GNN that sees the target geometry directly
   might extract more than the 57 summaries, which have only crude target features (counts, nearest distances, and
   chemotaxis at four length scales). The expected gain is modest, because the information is weak.
3. **Cheaper options first:** `PermutationInvariantEmbedding` for the target set (an exchangeable network in the Chan et al. and BayesFlow style, with no
   graph code), `TransformerEmbedding` for the trajectory (used in the repository before), and the 400-step data
   (already trained).
4. **Check the observation model before any encoder work.** The 11 experimental pairs share 22–82 frames (median 29). The model
   assumes about 49 turns per 50-sample window, because the time axis is normalised (`08`). If the real turning rate is
   lower, the information per window is lower too. Estimate the turning rate per frame from the data before trusting any
   bound.

## Recommended next steps (not started)

- Decide whether a GNN is worth the effort, using the 400-step and 50-step numbers above as the baseline.
- If yes: train a GNN and a `PermutationInvariantEmbedding` baseline on the same simulations and compare them on the validation
  set, with coverage and RMSE per target count. Use `z_score_x="none"` for graph inputs.
- If PyTorch Geometric is wanted, install it into `../myEnv` with versions compatible with `torch 2.5.1`. This was not done.
- Check the experimental turning rate before deciding how many turns the experimental model should assume.
