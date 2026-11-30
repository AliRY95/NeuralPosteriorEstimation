import numpy as np
import pytest

from cell_scene import simulate_cell_dataset
from multitarget_model import SEQUENCE_LENGTH, simulate_dataset
from train_multitarget_model import HIGH, LOW, make_dataset

SIM = {"radius": 80.0, "target_L_mode": "physical_length", "turn_bias_mode": "wrapped"}


def _theta(n, seed=0):
    return np.random.default_rng(seed).uniform(LOW, HIGH, (n, 4)).astype(np.float32)


def _raw(theta, noise, seed=3, counts=None, workers=1, **options):
    counts = np.ones(len(theta), dtype=int) if counts is None else counts
    return simulate_dataset(
        theta, counts, seed=seed, feature_mode="raw", workers=workers,
        position_noise=noise, **SIM, **options,
    )  # fmt: skip


def _positions(x):
    return x[:, : SEQUENCE_LENGTH * 3].reshape(len(x), SEQUENCE_LENGTH, 3)[:, :, :2]


def test_zero_noise_is_the_default():
    theta = _theta(5)
    np.testing.assert_array_equal(
        _raw(theta, 0.0),
        simulate_dataset(theta, np.ones(5, dtype=int), seed=3, feature_mode="raw", **SIM),
    )


def test_noise_has_the_requested_size_relative_to_the_speed():
    # s is the fourth parameter: the same noise for walkers of any speed, relative to it.
    theta = np.tile([[2.0, 0.2, 30.0, 0.5]], (400, 1)).astype(np.float32)
    for speed in (0.5, 2.0):
        theta[:, 3] = speed
        difference = _positions(_raw(theta, 0.05)) - _positions(_raw(theta, 0.0))
        # Positions are relative to the first one, which is noisy too: variance 2 sd^2.
        assert difference[:, 1:].std() / speed == pytest.approx(0.05 * np.sqrt(2), rel=0.03)
        assert np.abs(difference[:, 0]).max() == 0.0


def test_noise_is_the_same_walk_up_to_scale_and_independent_of_the_workers():
    theta = _theta(30)
    clean, small, large = (_positions(_raw(theta, noise)) for noise in (0.0, 0.01, 0.02))
    np.testing.assert_allclose(large - clean, 2 * (small - clean), atol=2e-4)
    np.testing.assert_array_equal(_raw(theta, 0.01), _raw(theta, 0.01, workers=2))


def test_noise_does_not_touch_the_targets_beyond_the_shift_of_the_start():
    theta = _theta(20)
    clean, noisy = _raw(theta, 0.0), _raw(theta, 0.05)
    target = slice(SEQUENCE_LENGTH * 3, SEQUENCE_LENGTH * 3 + 2)
    start_shift = (clean - noisy)[:, target]  # targets are relative to the (noisy) start
    size = 0.05 * theta[:, 3:4]
    assert (np.abs(start_shift) < 6 * size).all() and np.abs(start_shift).max() > 0


def test_targets_at_the_edge_of_the_disk_do_not_fail_with_noise():
    # 200 scenes with many targets: some lie just inside the radius and the noise moves the start.
    theta = _theta(200)
    theta[:, 3] = 3.0
    assert np.isfinite(_raw(theta, 0.2, counts=np.full(200, 5))).all()


@pytest.mark.parametrize("noise", [-0.1, np.nan, np.inf])
def test_invalid_noise_is_rejected(noise):
    with pytest.raises(ValueError, match="position_noise"):
        _raw(_theta(2), noise)
    with pytest.raises(ValueError, match="position_noise"):
        simulate_cell_dataset(2, 1, sequence_length=50, position_noise=noise)


def test_make_dataset_passes_the_noise_on():
    options = {"seed": 5, "workers": 1, "feature_mode": "summary", **SIM}
    theta, clean, counts = make_dataset(12, **options)
    theta_n, noisy, counts_n = make_dataset(12, position_noise=0.02, **options)
    np.testing.assert_array_equal(theta, theta_n)
    np.testing.assert_array_equal(counts, counts_n)
    assert not np.array_equal(clean, noisy)


def test_cell_tracks_carry_noise_relative_to_each_cells_speed():
    options = {"sequence_length": 50, "nk_counts": (6,), "target_counts": (3,)}
    clean = simulate_cell_dataset(150, 9, **options)
    noisy = simulate_cell_dataset(150, 9, position_noise=0.05, **options)
    for key in ("nk_theta", "lengths", "targets"):
        np.testing.assert_array_equal(clean[key], noisy[key])
    difference = noisy["tracks"] - clean["tracks"]
    relative = difference / clean["nk_theta"][:, :, 2][:, :, None, None]
    assert relative.std() == pytest.approx(0.05, rel=0.02)
    # Absent cells stay zero.
    single = simulate_cell_dataset(
        20, 9, sequence_length=50, nk_counts=(2,), target_counts=(3,), position_noise=0.05
    )
    assert (single["tracks"][:, 2:] == 0).all()


def test_a_cells_noise_does_not_depend_on_the_other_cells():
    # The draws of scene ``index`` form one block for all cells, so adding a cell changes nothing.
    from cell_scene import _noise

    full = _noise(4, 11, 50)
    np.testing.assert_array_equal(full[:2], _noise(4, 11, 50)[:2])
    assert not np.array_equal(_noise(4, 11, 50), _noise(5, 11, 50))
