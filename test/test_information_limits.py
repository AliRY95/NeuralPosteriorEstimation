import numpy as np
import pytest

import information_limits as limits
from multitarget_model import simulate_scene
from simulator_trajectory import Target, cancer_fields_gradient
from train_multitarget_model import HIGH, LOW


def _scene(params, count, index, seed=5):
    return simulate_scene(np.array(params, dtype=float), count, seed, index, **limits.SCENE)


def test_bound_without_information_is_the_prior_sd():
    assert limits.cramer_rao_rmse(lambda v: 0 * v, 2.0, 5.0) == pytest.approx(3 / np.sqrt(12), 1e-5)


@pytest.mark.parametrize("information", [0.5, 10.0, 4000.0])
def test_bound_with_constant_information_matches_the_closed_form(information):
    low, high = -1.0, 2.5
    u = (high - low) * np.sqrt(information) / 2
    expected = np.sqrt((1 - np.tanh(u) / u) / information)
    actual = limits.cramer_rao_rmse(lambda v: np.full_like(v, information), low, high)
    assert actual == pytest.approx(expected, rel=1e-4)
    assert actual < min(1 / np.sqrt(information), (high - low) / np.sqrt(12))


def test_bound_holds_for_a_problem_with_a_known_posterior():
    # theta uniform on [0, 1], x ~ N(theta, 0.3^2): the exact posterior mean is computable.
    rng = np.random.default_rng(0)
    theta = rng.uniform(size=40_000)
    x = theta + 0.3 * rng.normal(size=theta.size)
    grid = (np.arange(400) + 0.5) / 400
    weight = np.exp(-0.5 * ((x[:, None] - grid) / 0.3) ** 2)
    best = np.sqrt(np.mean((weight @ grid / weight.sum(1) - theta) ** 2))
    bound = limits.cramer_rao_rmse(lambda v: np.full_like(v, 1 / 0.09), 0.0, 1.0)
    assert 0.9 * best < bound < best


def test_turn_information_matches_sampling():
    rng = np.random.default_rng(1)
    for kappa in (1.0, 2.5, 4.0):
        turns = rng.vonmises(0.0, kappa, 400_000)
        about_kappa, about_mean = limits.turn_information(kappa)
        assert np.var(np.cos(turns)) == pytest.approx(about_kappa, rel=0.02)
        assert kappa**2 * np.mean(np.sin(turns) ** 2) == pytest.approx(about_mean, rel=0.02)
        # kappa and the mean angle carry separate information
        assert np.mean(np.cos(turns) * np.sin(turns)) == pytest.approx(0.0, abs=0.003)


def test_direction_matches_the_simulator():
    path, targets = _scene([2.0, 0.2, 15.0, 1.0], 4, 0)
    _, _, offset = limits.observable_turns(path, targets)
    sources = [Target(x, y, 0.01) for x, y in targets]
    direction = limits.preferred_direction(offset, np.array([15.0]))
    position = targets[0] - offset[:, 0]
    for k in range(0, len(offset), 7):
        gx, gy = cancer_fields_gradient(*position[k], sources, 1 / 15.0**2)
        assert np.cos(np.arctan2(gy, gx) - direction[k, 0]) == pytest.approx(1.0, abs=1e-9)


def test_single_target_direction_carries_no_information_about_the_length():
    path, targets = _scene([2.0, 0.2, 15.0, 1.0], 1, 1)
    _, _, offset = limits.observable_turns(path, targets)
    direction = limits.preferred_direction(offset, np.array([1.0, 80.0]))
    np.testing.assert_allclose(np.cos(direction[:, 0] - direction[:, 1]), 1.0, atol=1e-12)


def test_turns_follow_the_simulator_rule():
    # With a nearly deterministic turn every observed turn equals -d_tau * bearing.
    path, targets = _scene([1e6, 0.2, 15.0, 1.0], 3, 0)
    turn, heading, offset = limits.observable_turns(path, targets)
    direction = limits.preferred_direction(offset, np.array([15.0]))
    residual = limits.wrap(turn + 0.2 * limits.wrap(heading - direction[:, 0]))
    assert len(turn) > 20
    assert np.abs(residual).max() < 0.01


def test_exact_posterior_is_calibrated_and_respects_the_bound():
    theta = np.random.default_rng(3).uniform(LOW, HIGH, (600, 4))
    result = limits.exact_posteriors(theta, 1, 77, workers=2)
    np.testing.assert_allclose(result["covered"].mean(0), 0.9, atol=0.04)
    rmse = np.sqrt(np.mean((result["mean"] - theta[:, :3]) ** 2, axis=0))
    assert 0.95 * limits.kappa_bound(50) < rmse[0] < 1.25 * limits.kappa_bound(50)
    assert rmse[2] == pytest.approx(np.std(theta[:, 2]), rel=0.02)


def test_longer_walks_lower_the_bound():
    assert limits.kappa_bound(400) < 0.5 * limits.kappa_bound(50)
