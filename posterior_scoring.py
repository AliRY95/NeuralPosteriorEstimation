"""Score a trained density estimator on simulated scenes with known parameters."""

from __future__ import annotations

import numpy as np
import torch

MIN_ACCEPTED = 200
MAX_DRAWS = 200_000


def in_prior_samples(flow, condition, samples, low, high):
    """Rejection-sample one scene until enough draws fall inside the prior box.

    Returns the accepted draws and the accepted fraction. A posterior that leaks almost completely
    out of the box falls back to clipped draws and is reported with a fraction of zero.
    """
    total = len(samples)
    inside = samples[((samples >= low) & (samples <= high)).all(dim=1)]
    kept = [inside]
    while sum(map(len, kept)) < MIN_ACCEPTED and total < MAX_DRAWS:
        more = flow.sample((20_000,), condition=condition)[:, 0]
        total += len(more)
        kept.append(more[((more >= low) & (more <= high)).all(dim=1)])
    accepted = torch.cat(kept)
    if len(accepted) < 30:
        return torch.minimum(torch.maximum(samples, low), high), 0.0
    return accepted, len(accepted) / total


def score_posterior(
    flow,
    theta: np.ndarray,
    x: np.ndarray,
    low,
    high,
    *,
    draws: int = 1000,
    seed: int = 0,
    device: str = "cpu",
) -> dict[str, np.ndarray]:
    """Per scene: posterior mean and 90% interval, error, interval membership, log density of truth.

    Samples outside the prior box are rejected, and the log density is renormalised to match.
    """
    torch.manual_seed(seed)
    low = torch.as_tensor(low, dtype=torch.float32, device=device)
    high = torch.as_tensor(high, dtype=torch.float32, device=device)
    levels = torch.tensor([0.05, 0.95], device=device)
    means, lower, upper, covered, log_probs, accepted = [], [], [], [], [], []
    with torch.no_grad():
        for start in range(0, len(x), 50):
            batch = torch.from_numpy(x[start : start + 50]).to(device)
            truth = torch.from_numpy(theta[start : start + 50]).to(device)
            proposals = flow.sample((draws,), condition=batch)
            log_prob = flow.log_prob(truth.unsqueeze(0), batch).reshape(-1)
            for index in range(len(batch)):
                samples, fraction = in_prior_samples(
                    flow, batch[index : index + 1], proposals[:, index], low, high
                )
                bounds = torch.quantile(samples, levels, dim=0)
                means.append(samples.mean(0).cpu().numpy())
                lower.append(bounds[0].cpu().numpy())
                upper.append(bounds[1].cpu().numpy())
                inside = (truth[index] >= bounds[0]) & (truth[index] <= bounds[1])
                covered.append(inside.cpu().numpy())
                accepted.append(fraction)
                log_probs.append(log_prob[index].item() - np.log(max(fraction, 1 / MAX_DRAWS)))
    return {
        "mean": np.asarray(means),
        "lower": np.asarray(lower),
        "upper": np.asarray(upper),
        "error": np.asarray(means) - theta,
        "covered": np.asarray(covered),
        "log_prob": np.asarray(log_probs),
        "accepted": np.asarray(accepted),
    }


def rmse(error: np.ndarray) -> np.ndarray:
    """Root-mean-square over every axis but the last (the parameters)."""
    return np.sqrt(np.mean(np.square(error), axis=tuple(range(error.ndim - 1))))
