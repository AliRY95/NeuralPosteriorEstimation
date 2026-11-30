import numpy as np
import pytest
import torch

from posterior_scoring import MIN_ACCEPTED, in_prior_samples, rmse, score_posterior


class _LeakyFlow:
    """Samples are uniform on [0, width]; the prior box is [0, 1]."""

    def __init__(self, width, offset=0.0):
        self.width, self.offset = width, offset

    def sample(self, shape, condition):
        return torch.rand(*shape, 1, 1) * self.width + self.offset


@pytest.mark.parametrize("width", [1.0, 500.0])
def test_rejection_sampling_draws_more_when_the_posterior_leaks(width):
    flow, low, high = _LeakyFlow(width), torch.tensor([0.0]), torch.tensor([1.0])
    samples = flow.sample((1000,), None)[:, 0]
    kept, fraction = in_prior_samples(flow, None, samples, low, high)
    assert len(kept) >= MIN_ACCEPTED
    assert ((kept >= low) & (kept <= high)).all()
    assert abs(fraction * width - 1.0) < 0.35


def test_hopeless_posterior_is_reported_instead_of_crashing():
    flow, low, high = _LeakyFlow(1.0, offset=5.0), torch.tensor([0.0]), torch.tensor([1.0])
    samples = flow.sample((1000,), None)[:, 0]
    kept, fraction = in_prior_samples(flow, None, samples, low, high)
    assert fraction == 0.0 and (kept == 1.0).all()


class _GaussianFlow:
    """Posterior N(x, 0.1^2) for each of two parameters."""

    def sample(self, shape, condition):
        return condition + 0.1 * torch.randn(*shape, *condition.shape)

    def log_prob(self, theta, condition):
        return torch.distributions.Normal(condition, 0.1).log_prob(theta).sum(-1)


def test_scores_of_a_calibrated_posterior():
    rng = np.random.default_rng(0)
    theta = rng.uniform(2, 8, (2000, 2)).astype(np.float32)
    x = (theta + 0.1 * rng.normal(size=theta.shape)).astype(np.float32)
    scores = score_posterior(_GaussianFlow(), theta, x, [0.0, 0.0], [10.0, 10.0], draws=400)
    np.testing.assert_allclose(rmse(scores["error"]), 0.1, rtol=0.06)
    np.testing.assert_allclose(scores["covered"].mean(0), 0.9, atol=0.025)
    expected = 2 * (-np.log(0.1 * np.sqrt(2 * np.pi)) - 0.5)
    assert scores["log_prob"].mean() == pytest.approx(expected, abs=0.1)
    assert (scores["accepted"] == 1).all()


def test_rmse_averages_over_every_axis_but_parameters():
    error = np.array([[[3.0, 0.0], [4.0, 2.0]], [[0.0, 0.0], [5.0, 0.0]]])
    np.testing.assert_allclose(rmse(error), [np.sqrt(50 / 4), 1.0])
