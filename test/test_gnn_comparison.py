import json
import sys

import numpy as np
import pytest
import torch

import train_gnn_comparison as comparison
from gnn_model import SceneGraphNet
from multitarget_model import SEQUENCE_LENGTH, encode_summary, simulate_dataset
from train_multitarget_model import HIGH, LOW


def _theta(n, seed=0):
    return np.random.default_rng(seed).uniform(LOW, HIGH, (n, 4)).astype(np.float32)


def test_raw_and_summary_encodings_describe_the_same_walks():
    theta = _theta(6)
    counts = np.array([1, 2, 3, 4, 5, 1])
    raw = simulate_dataset(theta, counts, seed=11, feature_mode="raw", **comparison.SIM)
    summary = simulate_dataset(theta, counts, seed=11, feature_mode="summary", **comparison.SIM)
    times = np.arange(SEQUENCE_LENGTH, dtype=float)
    for row, count, expected in zip(raw, counts, summary, strict=True):
        positions = row[: SEQUENCE_LENGTH * 3].reshape(-1, 3)[:, :2]
        targets = row[SEQUENCE_LENGTH * 3 :].reshape(-1, 3)[:count, :2]
        np.testing.assert_allclose(
            encode_summary(times, positions, targets), expected, rtol=2e-2, atol=2e-2
        )


def test_reflection_changes_coordinates_but_not_a_mirrored_embedding():
    theta = _theta(4)
    raw = simulate_dataset(
        theta, np.array([1, 2, 3, 5]), seed=2, feature_mode="raw", **comparison.SIM
    )
    x = torch.from_numpy(raw)
    mirrored = comparison.reflect(x, torch.tensor([True, False, True, False]))
    torch.testing.assert_close(mirrored[1::2], x[1::2])
    nk, target = SEQUENCE_LENGTH * 3, slice(SEQUENCE_LENGTH * 3, None)
    flipped = mirrored[0, :nk].reshape(-1, 3)
    original = x[0, :nk].reshape(-1, 3)
    torch.testing.assert_close(flipped, original * torch.tensor([1.0, -1.0, 1.0]))
    torch.testing.assert_close(
        mirrored[0, target].reshape(-1, 3),
        x[0, target].reshape(-1, 3) * torch.tensor([1.0, -1.0, 1.0]),
    )
    assert SceneGraphNet()(mirrored).isfinite().all()


def _run(monkeypatch, root, model, epochs, *extra):
    argv = [
        "train", "train", "--model", model, "--root", str(root), "--n-sim", "600",
        "--batch-size", "100", "--epochs", str(epochs),
        "--workers", "1", "--threads", "1", "--noise", "0", *extra,
    ]  # fmt: skip
    monkeypatch.setattr(sys, "argv", argv)
    comparison.main()


@pytest.mark.parametrize("model", ["summary", "gnn"])
def test_interrupted_training_resumes_exactly(tmp_path, monkeypatch, model):
    _run(monkeypatch, tmp_path / "straight", model, 3)

    # Simulate a kill during the second epoch: the state of epoch 1 is all that survives.
    original = comparison.mean_loss
    calls = {"n": 0}

    def crash(*args):
        calls["n"] += 1
        if calls["n"] == 2:
            raise KeyboardInterrupt
        return original(*args)

    monkeypatch.setattr(comparison, "mean_loss", crash)
    with pytest.raises(KeyboardInterrupt):
        _run(monkeypatch, tmp_path / "resumed", model, 3)
    monkeypatch.setattr(comparison, "mean_loss", original)
    _run(monkeypatch, tmp_path / "resumed", model, 3)

    states = [
        torch.load(tmp_path / name / f"{model}_seed1" / "model.pt", weights_only=True)["state_dict"]
        for name in ("straight", "resumed")
    ]
    for key, value in states[0].items():
        torch.testing.assert_close(value, states[1][key], rtol=1e-5, atol=1e-6)


def test_resume_refuses_different_settings(tmp_path, monkeypatch):
    _run(monkeypatch, tmp_path, "summary", 1)
    (tmp_path / "summary_seed1" / "result.json").unlink()
    with pytest.raises(RuntimeError, match="different settings"):
        _run(monkeypatch, tmp_path, "summary", 2)


def test_variant_without_speed_infers_three_parameters_from_the_same_walks(tmp_path, monkeypatch):
    variant = ("--variant", "without_speed")
    for model in comparison.FEATURES:
        _run(monkeypatch, tmp_path, model, 1, *variant)
    report = tmp_path / "report.json"
    argv = [
        "train", "evaluate", *variant, "--root", str(tmp_path), "--scenes", "4", "--noise", "0",
        "--report", str(report), "--workers", "1", "--threads", "1",
    ]  # fmt: skip
    monkeypatch.setattr(sys, "argv", argv)
    comparison.main()

    result = json.loads(report.read_text())
    assert result["variant"] == "without_speed"
    for model in comparison.FEATURES:
        assert (tmp_path / "without_speed" / f"{model}_seed1" / "model.pt").exists()
        assert not (tmp_path / f"{model}_seed1").exists()
        assert set(result["groups"]["all"][model]["rmse"]) == {"kappa", "d_tau", "target_L"}
    # The checkpoint of the other variant has four parameters, so it is not a column here.
    assert "existing_checkpoint" not in result["groups"]["all"]
    # Both variants read the same cached walks.
    with np.load(tmp_path / "cache" / "train_raw_600.npz") as data:
        assert data["theta"].shape == (600, 4)


def test_noise_levels_have_their_own_folders_and_report_the_noise_free_networks(
    tmp_path, monkeypatch
):
    for model in comparison.FEATURES:
        _run(monkeypatch, tmp_path, model, 1)  # noise-free
        _run(monkeypatch, tmp_path, model, 1, "--noise", "0.05")
        assert (tmp_path / f"{model}_seed1" / "model.pt").exists()
        assert (tmp_path / "noise_0.05" / f"{model}_seed1" / "model.pt").exists()
    data = [np.load(f) for f in (
        tmp_path / "cache" / "train_raw_600.npz",
        tmp_path / "noise_0.05" / "cache" / "train_raw_600.npz",
    )]  # fmt: skip
    np.testing.assert_array_equal(data[0]["theta"], data[1]["theta"])
    assert not np.array_equal(data[0]["x"], data[1]["x"])

    report = tmp_path / "report.json"
    argv = [
        "train", "evaluate", "--noise", "0.05", "--root", str(tmp_path), "--scenes", "4",
        "--report", str(report), "--workers", "1", "--threads", "1",
    ]  # fmt: skip
    monkeypatch.setattr(sys, "argv", argv)
    comparison.main()
    result = json.loads(report.read_text())
    assert result["noise"] == 0.05
    for model in comparison.FEATURES:
        assert {model, f"{model}_without_noise"} <= set(result["groups"]["all"])
