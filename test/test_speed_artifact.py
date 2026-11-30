import json
import sys

import numpy as np
from scipy.special import k1

import speed_artifact
from simulator_trajectory import SLOW_DOWN_RADIUS
from train_multitarget_model import HIGH, LOW


def test_features_are_finite_and_ignore_rotation():
    x, _ = speed_artifact.walks(8, seed=1, workers=1)
    # In double precision: rounding to single precision would be magnified by the features.
    x = x.astype(np.float64)
    a = speed_artifact.features(x, 0.0, np.random.default_rng(0))
    assert a.shape == (8, 3 * speed_artifact.STEPS + 1)
    assert np.isfinite(a).all()
    cos, sin = np.cos(0.9), np.sin(0.9)
    turned = x.copy()
    for start in range(0, x.shape[1], 3):
        px, py = x[:, start], x[:, start + 1]
        turned[:, start], turned[:, start + 1] = cos * px - sin * py, sin * px + cos * py
    b = speed_artifact.features(turned, 0.0, np.random.default_rng(0))
    np.testing.assert_allclose(b, a, rtol=1e-3, atol=1e-3)


def test_the_cleanest_steps_show_the_slow_down_of_the_simulator():
    # Walker moving on a line at constant heading, far enough from turns: the shortfall of a step
    # equals the difference in K1(r / L) between it and the longest step.
    length, s = 40.0, 1.0
    r = 30.0 + np.arange(50) * s
    factor = np.exp(-k1(r / length) * SLOW_DOWN_RADIUS / (SLOW_DOWN_RADIUS * k1(SLOW_DOWN_RADIUS)))
    steps = s * factor[:-1]
    position = np.concatenate(([0.0], np.cumsum(steps)))
    nk = np.zeros((1, 50, 3))
    nk[0, :, 0] = position
    x = np.concatenate([nk.reshape(1, -1), np.zeros((1, 15))], axis=1)
    x[0, 150:153] = (-30.0, 0.0, 1.0)
    found = speed_artifact.features(x.astype(np.float64), 0.0, np.random.default_rng(0))
    shortfall = np.sort(10 ** found[0, : speed_artifact.STEPS] - 1e-2)
    expected = np.sort(k1(r[:-1] / length) - k1(r[:-1] / length).min())[: speed_artifact.STEPS]
    np.testing.assert_allclose(shortfall, expected, rtol=0.1, atol=0.02)


def test_noise_free_steps_reveal_the_length_and_noisy_ones_do_not():
    train = speed_artifact.walks(6000, seed=2, workers=1)
    test = speed_artifact.walks(800, seed=3, workers=1)
    clean = speed_artifact.fit_and_score(train, test, 0.0, 30)
    noisy = speed_artifact.fit_and_score(train, test, 0.01, 30)
    assert clean["rmse"] < 0.8 * clean["prior_mean_guess"]
    assert noisy["rmse"] > 0.9 * noisy["prior_mean_guess"]


def test_main_writes_a_report(tmp_path, monkeypatch):
    output = tmp_path / "artifact.json"
    argv = ["x", "--train", "300", "--test", "50", "--epochs", "1", "--workers", "1"]
    monkeypatch.setattr(sys, "argv", argv + ["--threads", "1", "--output", str(output)])
    speed_artifact.main()
    report = json.loads(output.read_text())
    assert [row["noise"] for row in report["results"]] == list(speed_artifact.NOISES)
    assert all(row["rmse"] > 0 for row in report["results"])


def test_walks_come_from_the_prior_of_the_training_walks():
    _, theta = speed_artifact.walks(500, seed=4, workers=1)
    assert (theta >= LOW).all() and (theta <= HIGH).all()
