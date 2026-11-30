import numpy as np
import pytest

from simulator_trajectory import (
    Target,
    Trajectory,
    _distant_gradient_direction,
    cancer_field,
    cancer_field_gradient,
    cancer_fields,
    cancer_fields_gradient,
    cancer_stopping_radius,
    first_passage_time,
    first_target_passage_time,
    mean_first_passage_time,
    plot_field,
    simulate_codling_walk,
    simulate_population,
)

THETA = {"kappa": 2.0, "d_tau": 0.2, "target_L": 2.0}
CONFIG = {
    "field_type": "cancer",
    "target_Q": 0.01,
    "target_x0": 1.0,
    "target_y0": 1.0,
    "seed": 42,
    "T_max": 3.0,
    "lambda_": 1.0,
    "theta_init": 0.0,
}


@pytest.mark.parametrize(
    ("mode", "expected_x", "expected_y"),
    [
        (
            "direct",
            [0, 1.80722535, 1.81317138, 1.78515038, 0.88487942],
            [0, 1.58555790, 1.49932799, 1.43470792, 1.39459662],
        ),
        (
            "legacy",
            [0, 1.80600611, 1.81194385, 1.78394663, 0.88462850],
            [0, 1.58448820, 1.49834071, 1.43378713, 1.39381052],
        ),
    ],
)
def test_seeded_single_target_compatibility(mode, expected_x, expected_y):
    config = {**CONFIG, "target_L_mode": mode}
    old = simulate_codling_walk(THETA, config)
    new = simulate_codling_walk(THETA, {**config, "targets": [{"x": 1, "y": 1, "Q": 0.01}]})
    np.testing.assert_allclose(old.x, expected_x, atol=1e-8)
    np.testing.assert_allclose(old.y, expected_y, atol=1e-8)
    np.testing.assert_array_equal(old.x, new.x)
    np.testing.assert_array_equal(old.y, new.y)
    np.testing.assert_array_equal(old.t, new.t)
    parameter = 2 if mode == "direct" else 0.01
    assert cancer_stopping_radius(THETA, config) == pytest.approx(1e-4 / np.sqrt(parameter))


def test_sources_superpose_and_symmetric_gradients_cancel():
    targets = [Target(-2, 0, 0.01), Target(2, 0, 0.03)]
    x, y, parameter = 0.3, 0.4, 0.5
    assert cancer_fields(x, y, targets, parameter) == pytest.approx(
        sum(cancer_field(x, y, t.x, t.y, t.strength, parameter) for t in targets)
    )
    expected = sum(
        np.array(cancer_field_gradient(x, y, t.x, t.y, t.strength, parameter)) for t in targets
    )
    np.testing.assert_allclose(cancer_fields_gradient(x, y, targets, parameter), expected)
    h = 1e-5
    finite_difference = (
        (cancer_fields(x + h, y, targets, parameter) - cancer_fields(x - h, y, targets, parameter))
        / (2 * h),
        (cancer_fields(x, y + h, targets, parameter) - cancer_fields(x, y - h, targets, parameter))
        / (2 * h),
    )
    np.testing.assert_allclose(expected, finite_difference, rtol=1e-8)
    np.testing.assert_allclose(
        cancer_fields_gradient(0, 0, [Target(-2, 0, 1), Target(2, 0, 1)], parameter),
        [0, 0],
        atol=1e-14,
    )


def test_multi_target_trajectory_and_at_source_are_finite():
    config = {**CONFIG, "targets": [{"x": 1, "y": 1}, {"x": -2, "y": 3, "Q": 0.02}]}
    multi = simulate_codling_walk(THETA, config)
    single = simulate_codling_walk(THETA, CONFIG)
    assert not np.array_equal(multi.x, single.x)
    at_source = simulate_codling_walk(THETA, {**config, "initial_x": 1, "initial_y": 1})
    np.testing.assert_array_equal(at_source.x, np.ones_like(at_source.x))
    np.testing.assert_array_equal(at_source.y, np.ones_like(at_source.y))
    assert np.isfinite(at_source.t).all()


def test_rng_argument_is_used_and_reproducible():
    first = simulate_population(THETA, {**CONFIG, "N_pop": 2}, np.random.default_rng(7))
    again = simulate_population(THETA, {**CONFIG, "N_pop": 2}, np.random.default_rng(7))
    other = simulate_population(THETA, {**CONFIG, "N_pop": 2}, np.random.default_rng(8))
    for a, b in zip(first, again, strict=True):
        np.testing.assert_array_equal(a.x, b.x)
    assert not np.array_equal(first[0].x, other[0].x)
    assert not np.array_equal(first[0].x, first[1].x)


def test_contact_interpolates_crossings_and_respects_horizon():
    traj = Trajectory(
        np.array([0.0, 10.0]), np.array([0.0, 10.0]), np.array([0.0, 0.0]), np.array([0.0])
    )
    targets = [(8.0, 0.0), (4.0, 0.0)]
    assert first_target_passage_time(traj, targets, 1) == pytest.approx((3, 1))
    assert first_passage_time(traj, 4, 0, 1) == pytest.approx(3)
    assert first_target_passage_time(traj, targets, 1, horizon=2.9) is None
    assert first_target_passage_time(traj, [(0.0, 0.0)], 1) == (0, 0)
    assert first_target_passage_time(traj, [(4.0, 1.0)], 1) == pytest.approx((4, 0))
    assert first_target_passage_time(traj, [(4.0, 2.0)], 1) is None


def test_multi_target_mfpt_uses_first_target_and_censors_horizon(monkeypatch):
    traj = Trajectory(
        np.array([0.0, 10.0]), np.array([0.0, 10.0]), np.array([0.0, 0.0]), np.array([0.0])
    )
    monkeypatch.setattr("simulator_trajectory.simulate_population", lambda **kwargs: [traj])
    config = {**CONFIG, "targets": [{"x": 8, "y": 0}, {"x": 4, "y": 0}]}
    result = mean_first_passage_time(THETA, config, capture_radius=1, n_repeats=1)
    assert result["mfpt"] == pytest.approx(3)
    assert result["arrival_fraction"] == 1
    censored = mean_first_passage_time(THETA, {**config, "T_max": 2}, capture_radius=1, n_repeats=1)
    assert censored["arrival_fraction"] == 0
    assert censored["mfpt_capped"] == 2
    with pytest.raises(ValueError, match="single stopping radius"):
        mean_first_passage_time(THETA, config, n_repeats=1)


def test_real_multi_target_mfpt_initial_contact():
    config = {**CONFIG, "targets": [{"x": 4, "y": 0}, {"x": 0, "y": 0}]}
    result = mean_first_passage_time(THETA, config, capture_radius=0.1, n_repeats=3)
    assert result["arrival_fraction"] == 1
    assert result["mfpt"] == 0
    assert result["mfpt_capped"] == 0


@pytest.mark.parametrize(
    "changes",
    [
        {"targets": []},
        {"targets": [{"x": 0}]},
        {"targets": [{"x": 0, "y": 0, "Q": -1}]},
        {"target_L_mode": "unknown"},
        {"turn_bias_mode": "unknown"},
        {"lambda_": 0},
        {"field_type": "unknown"},
    ],
)
def test_invalid_config_fails_explicitly(changes):
    with pytest.raises(ValueError):
        simulate_codling_walk(THETA, {**CONFIG, **changes})


def test_multi_target_plot(tmp_path):
    config = {**CONFIG, "target_L_mode": "direct", "targets": [{"x": -1, "y": 0}, {"x": 1, "y": 0}]}
    plot_field("cancer", THETA, config, resolution=8, out_dir=str(tmp_path))
    assert len(list(tmp_path.glob("field_cancer*.png"))) == 1


def test_physical_length_matches_inverse_square_coefficient():
    physical = {**CONFIG, "target_L_mode": "physical_length"}
    direct = {**CONFIG, "target_L_mode": "direct"}
    length = 20.0
    physical_theta = {**THETA, "target_L": length}
    coefficient_theta = {**THETA, "target_L": 1 / length**2}
    a = simulate_codling_walk(physical_theta, physical)
    b = simulate_codling_walk(coefficient_theta, direct)
    np.testing.assert_array_equal(a.x, b.x)
    np.testing.assert_array_equal(a.y, b.y)
    assert cancer_stopping_radius(physical_theta, physical) == pytest.approx(1e-4 * length)


@pytest.mark.parametrize("length", [0.0, -1.0, float("nan")])
def test_physical_length_must_be_positive_and_finite(length):
    with pytest.raises(ValueError, match="physical target length"):
        simulate_codling_walk(
            {**THETA, "target_L": length}, {**CONFIG, "target_L_mode": "physical_length"}
        )


def test_wrapped_turning_is_rotation_equivariant():
    base = {
        **CONFIG,
        "target_x0": 0.0,
        "target_y0": 0.0,
        "initial_x": -20.0,
        "initial_y": 0.0,
        "T_max": 49.0,
        "theta_init": 0.0,
        "seed": 900,
        "turn_bias_mode": "wrapped",
    }
    angle = -3.0
    cosine, sine = np.cos(angle), np.sin(angle)
    rotation = np.array([[cosine, -sine], [sine, cosine]])
    rotated_config = {
        **base,
        "initial_x": -20 * cosine,
        "initial_y": -20 * sine,
        "theta_init": angle,
    }
    original = simulate_codling_walk(THETA, base)
    rotated = simulate_codling_walk(THETA, rotated_config)
    np.testing.assert_allclose(original.t, rotated.t, atol=1e-12)
    expected = np.column_stack((original.x, original.y)) @ rotation.T
    np.testing.assert_allclose(np.column_stack((rotated.x, rotated.y)), expected, atol=1e-9)


def test_linear_field_speed_is_constant():
    # Rounding in a finite-difference gradient used to push it past the slow-down threshold,
    # which froze almost every step.
    config = {"field_type": "linear", "T_max": 200.0, "s": 1.5, "seed": 1}
    walk = simulate_codling_walk({"kappa": 2.0, "d_tau": 0.05}, config)
    speeds = np.hypot(np.diff(walk.x), np.diff(walk.y)) / np.diff(walk.t)
    np.testing.assert_allclose(speeds, 1.5)


@pytest.mark.parametrize("start", [60.0, 100.0, 400.0])
def test_chemotaxis_does_not_switch_off_where_the_gradient_underflows(start):
    # sqrt(80) * 100 = 894 is past the point where K1 underflows to zero. With a nearly
    # deterministic turn and d_tau = 1 every step must head straight for the target.
    theta = {"kappa": 1e8, "d_tau": 1.0, "target_L": 80.0}
    config = {
        **CONFIG,
        "target_L_mode": "direct",
        "turn_bias_mode": "wrapped",
        "target_x0": 0.0,
        "target_y0": 0.0,
        "initial_x": start,
        "theta_init": 1.0,
        "s": 0.1,
    }
    walk = simulate_codling_walk(theta, config)
    np.testing.assert_allclose(np.abs(walk.segment_angles), np.pi, atol=1e-2)


def test_underflow_direction_matches_the_gradient_where_both_exist():
    targets = [Target(3.0, 4.0, 0.01), Target(-2.0, 6.0, 0.03), Target(5.0, -5.0, 0.01)]
    for parameter in (0.01, 1.0, 60.0):
        gradient = np.array(cancer_fields_gradient(1.0, 2.0, targets, parameter))
        direction = np.array(_distant_gradient_direction(1.0, 2.0, targets, parameter))
        np.testing.assert_allclose(
            gradient / np.linalg.norm(gradient), direction / np.linalg.norm(direction), atol=1e-12
        )


def test_plotted_concentration_peaks_at_the_source():
    center = cancer_field(0, 0, 0, 0, 0.01, 0.04)
    outside = [cancer_field(r, 0, 0, 0, 0.01, 0.04) for r in (0.001, 0.004, 0.1, 1.0)]
    assert center == outside[0]
    assert np.all(np.diff([center, *outside[1:]]) < 0)


def test_field_plot_handles_a_target_on_the_grid(tmp_path):
    config = {**CONFIG, "targets": [{"x": 0.0, "y": 0.0}]}
    plot_field("cancer", THETA, config, resolution=9, out_dir=str(tmp_path))
    plot_field("linear", resolution=5, out_dir=str(tmp_path))
    assert len(list(tmp_path.glob("field_*.png"))) == 2


def test_equal_lengths_per_target_match_a_shared_length_exactly():
    places = [{"x": 12.0, "y": 3.0}, {"x": -8.0, "y": 9.0}, {"x": 2.0, "y": -15.0}]
    config = {**CONFIG, "T_max": 40.0, "target_L_mode": "physical_length"}
    shared = simulate_codling_walk({**THETA, "target_L": 11.0}, {**config, "targets": places})
    each = [{**place, "L": 11.0} for place in places]
    own = simulate_codling_walk({"kappa": 2.0, "d_tau": 0.2}, {**config, "targets": each})
    np.testing.assert_array_equal(shared.x, own.x)
    np.testing.assert_array_equal(shared.y, own.y)


def test_gradient_with_different_lengths_is_the_gradient_of_the_concentration():
    targets = [Target(3.0, 4.0, 0.01), Target(-2.0, 6.0, 0.03), Target(5.0, -5.0, 0.01)]
    parameters = [1 / 4.0, 1 / 100.0, 1 / 900.0]
    gradient = cancer_fields_gradient(1.0, 2.0, targets, parameters)
    h = 1e-5
    numeric = [
        (
            cancer_fields(1.0 + dx, 2.0 + dy, targets, parameters)
            - cancer_fields(1.0 - dx, 2.0 - dy, targets, parameters)
        )
        / (2 * h)
        for dx, dy in ((h, 0), (0, h))
    ]
    np.testing.assert_allclose(gradient, numeric, rtol=1e-7)
    direction = _distant_gradient_direction(1.0, 2.0, targets, parameters)
    np.testing.assert_allclose(
        np.arctan2(gradient[1], gradient[0]), np.arctan2(direction[1], direction[0]), atol=1e-10
    )


def test_own_length_changes_the_walk_and_must_be_valid():
    config = {**CONFIG, "T_max": 40.0, "target_L_mode": "physical_length"}
    walks = [
        simulate_codling_walk(
            {"kappa": 2.0, "d_tau": 0.2},
            {**config, "targets": [{"x": 20, "y": 0, "L": length}, {"x": 0, "y": 15, "L": 10.0}]},
        )
        for length in (3.0, 60.0)
    ]
    assert not np.array_equal(walks[0].x, walks[1].x)
    with pytest.raises(ValueError, match="physical target length"):
        bad = {**config, "targets": [{"x": 20, "y": 0, "L": -1.0}]}
        simulate_codling_walk({"kappa": 2.0, "d_tau": 0.2}, bad)


def test_slow_down_radius_defaults_to_the_old_rule_and_must_be_positive():
    config = {**CONFIG, "seed": 4, "T_max": 30.0}
    default = simulate_codling_walk(THETA, config)
    explicit = simulate_codling_walk(THETA, {**config, "slow_down_radius": 1e-4})
    np.testing.assert_array_equal(default.x, explicit.x)
    with pytest.raises(ValueError, match="slow_down_radius"):
        simulate_codling_walk(THETA, {**config, "slow_down_radius": 0.0})


def test_slow_down_radius_moves_the_stopping_distance():
    length = 10.0
    theta = {"kappa": 2.0, "d_tau": 0.2, "target_L": length}
    for radius in (1e-4, 0.3):
        config = {
            "field_type": "cancer",
            "target_L_mode": "physical_length",
            "target_Q": 0.01,
            "targets": [{"x": 0.0, "y": 0.0}],
            "slow_down_radius": radius,
            "initial_x": 0.2 * length,
            "T_max": 5.0,
            "s": 0.001,
            "seed": 1,
        }
        assert cancer_stopping_radius(theta, config) == pytest.approx(radius * length)
        walk = simulate_codling_walk(theta, config)
        moved = np.hypot(np.diff(walk.x), np.diff(walk.y)).sum() > 0
        assert moved == (radius < 0.2)
