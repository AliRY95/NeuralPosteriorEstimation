import json
import sys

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


def _speeds(path):
    position = np.column_stack((path.x, path.y))
    distance, duration = np.linalg.norm(np.diff(position, axis=0), axis=1), np.diff(path.t)
    moving = (distance > 0) & (duration > 0)
    return position[:-1][moving], np.log(distance[moving] / duration[moving])


@pytest.mark.parametrize("radius", [limits.SLOW_DOWN_RADIUS, 0.05])
@pytest.mark.parametrize("count", [1, 3])
def test_speed_factor_matches_the_simulator(count, radius):
    params = np.array([2.0, 0.2, 25.0, 1.7])
    path, targets = simulate_scene(params, count, 5, 2, slow_down_radius=radius, **limits.SCENE)
    position, log_speed = _speeds(path)
    factor = limits.log_speed_factor(position, targets, np.array([25.0]), radius)[:, 0]
    np.testing.assert_allclose(log_speed, np.log(1.7) + factor, atol=1e-9)


def test_noise_free_speeds_determine_the_length_of_one_target():
    for index, length in enumerate((20.0, 40.0, 60.0, 75.0)):
        params = np.array([2.0, 0.2, length, 1.5])
        estimates = limits.length_estimates(params, 1, 5, index, limits.SLOW_DOWN_RADIUS)
        assert estimates["speed 0"] == pytest.approx(length, abs=0.2)
        assert estimates["both 0"] == pytest.approx(length, abs=0.2)
        # The turns alone say nothing about one target, so the estimate is the prior mean.
        assert estimates["turns"] == pytest.approx(40.5, abs=0.2)


def test_realistic_noise_hides_the_slow_down_of_the_present_simulator():
    for index in range(4):
        params = np.array([2.0, 0.2, 60.0, 1.5])
        estimates = limits.length_estimates(params, 1, 5, index, limits.SLOW_DOWN_RADIUS)
        assert estimates["speed 0.1"] == pytest.approx(40.5, abs=2.0)


def test_a_larger_slow_down_radius_makes_the_length_visible():
    errors = {}
    for radius in (limits.SLOW_DOWN_RADIUS, 0.3):
        estimates = [
            (limits.length_estimates(np.array([2.0, 0.2, v, 1.5]), 1, 5, i, radius), v)
            for i, v in enumerate((15.0, 30.0, 50.0, 70.0))
        ]
        usable = [(e["speed 0.05"], v) for e, v in estimates if e is not None]
        errors[radius] = np.sqrt(np.mean([(mean - v) ** 2 for mean, v in usable]))
    assert errors[0.3] < 0.7 * errors[limits.SLOW_DOWN_RADIUS]


def test_impossible_lengths_are_excluded_by_movement():
    # A walker that moved at distance 5 from a target cannot have stopped there, so with a radius
    # of one decay length L must be below 5.
    position, targets = np.array([[5.0, 0.0]]), np.zeros((1, 2))
    factor = limits.log_speed_factor(position, targets, np.array([2.0, 4.9, 5.1, 20.0]), 1.0)[0]
    np.testing.assert_array_equal(np.isfinite(factor), [True, True, False, False])


def test_frozen_walkers_give_no_estimate():
    params = np.array([2.0, 0.2, 80.0, 1.0])
    results = [limits.length_estimates(params, 5, 5, i, 0.9) for i in range(12)]
    assert any(result is None for result in results)


def test_speed_report_covers_every_radius_and_noise(tmp_path, monkeypatch):
    output = tmp_path / "speed.json"
    argv = ["x", "speed", "--scenes", "4", "--workers", "1", "--output", str(output)]
    monkeypatch.setattr(sys, "argv", argv)
    limits.main()
    report = json.loads(output.read_text())
    assert list(report["radii"]) == [f"{radius:g}" for radius in limits.SPEED_RADII]
    for entry in report["radii"].values():
        for group in ("1 target", "2-5 targets"):
            keys = {"turns"} | {f"{k} {n:g}" for k in ("speed", "both") for n in report["noise"]}
            assert set(entry[group]["rmse"]) == keys


def test_append_keeps_the_other_walk_lengths(tmp_path, monkeypatch):
    output = tmp_path / "limits.json"
    for steps, extra in (("100", []), ("50", ["--append"])):
        argv = ["x", "--steps", steps, "--scenes", "2", "--workers", "1", "--output", str(output)]
        monkeypatch.setattr(sys, "argv", argv + extra)
        limits.main()
    assert list(json.loads(output.read_text())["steps"]) == ["50", "100"]
