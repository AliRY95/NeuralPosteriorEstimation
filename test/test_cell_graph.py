import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import cell_graph
import cell_scene
import information_limits as limits
import train_cell_graph
from simulator_trajectory import simulate_codling_walk


def _data(scenes=12, samples=50, seed=3, **options):
    return cell_scene.simulate_cell_dataset(scenes, seed, sequence_length=samples, **options)


def _tensors(data):
    return train_cell_graph.as_tensors(data)


def _run(net, data):
    return net(*(data[key] for key in ("tracks", "targets", "nk_mask", "target_mask")))


def _net():
    torch.manual_seed(0)
    return cell_graph.CellGraphNet().double().eval()


def _double(data):
    return {k: v if v.dtype == torch.bool else v.double() for k, v in _tensors(data).items()}


def test_scenes_do_not_depend_on_the_number_of_workers():
    one, two = _data(workers=1), _data(workers=2)
    for key in one:
        np.testing.assert_array_equal(one[key], two[key])


def test_scene_uses_each_cells_own_parameters():
    theta = np.array([[2.0, 0.2, 1.0], [3.5, 0.25, 2.0]])
    paths, targets = cell_scene.simulate_cells(theta, [5.0, 40.0], 7, 0, 50)
    speeds = [np.hypot(np.diff(p.x), np.diff(p.y)) / np.diff(p.t) for p in paths]
    np.testing.assert_allclose([np.median(v) for v in speeds], [1.0, 2.0], rtol=1e-2)
    swapped, same = cell_scene.simulate_cells(theta, [40.0, 5.0], 7, 0, 50)
    np.testing.assert_array_equal(targets, same)
    assert not np.array_equal(paths[0].x, swapped[0].x)


def test_masks_and_counts_cover_the_requested_grid():
    data = cell_scene.draw_parameters(60, 0, (1, 4), (2, 5))
    counts = set(zip(data["nk_mask"].sum(1), data["target_mask"].sum(1), strict=True))
    assert counts == {(1, 2), (1, 5), (4, 2), (4, 5)}
    assert (data["lengths"][~data["target_mask"]] == 0).all()
    assert (data["lengths"][data["target_mask"]] >= 1).all()


def test_training_and_test_scenes_have_the_same_counts(tmp_path):
    args = SimpleNamespace(root=tmp_path, samples=50, workers=1, noise=0.0)
    seeds = {"train": train_cell_graph.TRAIN_SEED, "test": train_cell_graph.TEST_SEED}
    data = {name: train_cell_graph.dataset(args, name, 60, seed) for name, seed in seeds.items()}
    counts = {
        name: sorted(zip(d["nk_mask"].sum(1), d["target_mask"].sum(1), strict=True))
        for name, d in data.items()
    }
    everything = sorted((m, n) for m in range(1, 7) for n in range(1, 6))
    assert counts["train"] == counts["test"] == sorted(everything * 2)
    assert not np.array_equal(data["train"]["nk_theta"], data["test"]["nk_theta"])


def test_outputs_are_normalised_and_one_per_present_cell():
    data = _double(_data())
    nk, target = _run(_net(), data)
    assert nk.shape == (int(data["nk_mask"].sum()), 2, cell_graph.BINS)
    assert target.shape == (int(data["target_mask"].sum()), cell_graph.BINS)
    torch.testing.assert_close(nk.exp().sum(-1), torch.ones(nk.shape[:2]).double())


def test_rotation_and_translation_do_not_change_the_posteriors():
    data, net = _double(_data()), _net()
    c, s = np.cos(0.7), np.sin(0.7)
    matrix = torch.tensor([[c, s], [-s, c]])
    moved = {**data, "tracks": data["tracks"] @ matrix + 3.0}
    moved["targets"] = data["targets"] @ matrix + 3.0
    for a, b in zip(_run(net, data), _run(net, moved), strict=True):
        torch.testing.assert_close(a, b, atol=1e-7, rtol=1e-7)


def test_reordering_cells_reorders_the_posteriors():
    data = _double(_data(1, nk_counts=(6,), target_counts=(5,)))
    net = _net()
    nk, target = _run(net, data)
    nk_order, target_order = torch.tensor([3, 0, 5, 1, 4, 2]), torch.tensor([4, 2, 0, 3, 1])
    shuffled = {
        **data,
        "tracks": data["tracks"][:, nk_order],
        "targets": data["targets"][:, target_order],
    }
    nk_shuffled, target_shuffled = _run(net, shuffled)
    torch.testing.assert_close(nk[nk_order], nk_shuffled, atol=1e-9, rtol=1e-9)
    torch.testing.assert_close(target[target_order], target_shuffled, atol=1e-9, rtol=1e-9)


def test_absent_cells_and_other_scenes_have_no_influence():
    data, net = _double(_data()), _net()
    nk, target = _run(net, data)
    garbage = {key: value.clone() for key, value in data.items()}
    garbage["tracks"][~data["nk_mask"]] = 99.0
    garbage["targets"][~data["target_mask"]] = -55.0
    for a, b in zip((nk, target), _run(net, garbage), strict=True):
        torch.testing.assert_close(a, b, atol=1e-9, rtol=1e-9)
    alone = {key: value[4:5] for key, value in data.items()}
    rows = data["nk_mask"].nonzero()[:, 0] == 4
    torch.testing.assert_close(nk[rows], _run(net, alone)[0], atol=1e-9, rtol=1e-9)


def test_mirror_augmentation_flips_whole_scenes():
    data = _tensors(_data())
    mirrored = train_cell_graph.mirrored(data, torch.Generator().manual_seed(1))
    flipped = (mirrored["targets"] != data["targets"]).flatten(1).any(1)
    assert 0 < flipped.sum() < len(flipped)
    sign = torch.tensor([1.0, -1.0])
    torch.testing.assert_close(mirrored["tracks"][flipped], data["tracks"][flipped] * sign)
    torch.testing.assert_close(mirrored["targets"][~flipped], data["targets"][~flipped])


def test_gain_is_zero_for_the_prior_and_summary_matches_a_known_density():
    uniform = torch.full((1000, cell_graph.BINS), -np.log(cell_graph.BINS), dtype=torch.double)
    truth = torch.linspace(1.01, 79.99, 1000).double()
    mean, covered = cell_graph.summarise(uniform, truth, 2)
    assert mean[0].item() == pytest.approx(40.5)
    assert covered.double().mean().item() == pytest.approx(0.9, abs=0.01)
    nk = torch.stack((uniform, uniform), dim=1)
    theta = torch.stack((torch.full((1000,), 2.0), torch.full((1000,), 0.2)), dim=-1)
    for value in cell_graph.information_gain((nk, uniform), theta, truth).values():
        torch.testing.assert_close(value, torch.zeros(1000).double(), atol=1e-9, rtol=0)


def test_gradients_are_finite_including_a_frozen_cell():
    data = _tensors(_data(4))
    data["tracks"][0, 0] = 0.0
    net = cell_graph.CellGraphNet()
    loss = -sum(v.mean() for v in train_cell_graph.gains(net, data).values())
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)


def _exact(scenes, nk, targets, seed=21, **options):
    data = cell_scene.draw_parameters(scenes, seed, (nk,), (targets,))
    rows = []
    for i in range(scenes):
        theta, lengths = data["nk_theta"][i, :nk], data["lengths"][i, :targets]
        paths, places = cell_scene.simulate_cells(theta, lengths, seed, i, 50)
        rows.append(limits.exact_cell_posterior(paths, places, theta, lengths, **options))
    return data, rows


def test_exact_cell_posterior_is_calibrated():
    _, rows = _exact(60, 3, 2, candidates=1024, grid=30)
    nk = np.concatenate([row["nk_covered"] for row in rows])
    lengths = np.concatenate([row["length_covered"] for row in rows])
    np.testing.assert_allclose(nk.mean(0), 0.9, atol=0.07)
    np.testing.assert_allclose(lengths.mean(), 0.9, atol=0.08)


def test_exact_cell_posterior_of_one_target_is_the_prior():
    _, rows = _exact(3, 4, 1, candidates=1024, grid=30)
    for row in rows:
        np.testing.assert_allclose(row["length_mean"], 40.5, atol=0.2)


def test_exact_cell_posterior_agrees_with_the_shared_length_posterior():
    # One NK cell, one target: both calculations must give the same kappa and d_tau.
    for index in range(3):
        theta = np.random.default_rng(index).uniform(limits.LOW, limits.HIGH)
        path, targets = limits.simulate_scene(theta, 1, 5, index, **limits.SCENE)
        one = limits.exact_posterior(path, targets, theta)
        cell = limits.exact_cell_posterior(
            [path], targets, [theta[:2]], [theta[2]], candidates=256, grid=60
        )
        np.testing.assert_allclose(cell["nk_mean"][0], one["mean"][:2], rtol=2e-3)


def test_exact_direction_matches_the_simulator():
    # A nearly deterministic walker: the evidence must peak at the true set of lengths.
    sources = [{"x": 15.0, "y": 4.0, "L": 6.0}, {"x": -12.0, "y": 9.0, "L": 30.0}]
    config = {
        "field_type": "cancer",
        "target_L_mode": "physical_length",
        "turn_bias_mode": "wrapped",
        "target_Q": 0.01,
        "targets": sources,
        "T_max": 60.0,
        "lambda_": 1.0,
        "s": 0.3,
        "theta_init": 0.4,
        "seed": 1,
    }
    path = simulate_codling_walk({"kappa": 1e5, "d_tau": 0.2}, config)
    targets = np.array([[15.0, 4.0], [-12.0, 9.0]])
    grid = np.array([2.0, 6.0, 30.0, 70.0])
    columns = np.array([(a, b) for a in range(4) for b in range(4)])
    evidence, _, _ = limits._cell_evidence(
        path, targets, columns, grid, np.linspace(50.0, 200.0, 5), np.linspace(0.18, 0.22, 5)
    )
    assert tuple(columns[np.argmax(evidence)]) == (1, 2)


def test_training_and_evaluation_run_end_to_end(tmp_path, monkeypatch):
    common = ["--root", str(tmp_path / "run"), "--workers", "2", "--threads", "1", "--noise", "0"]
    short = ["--scenes", "60", "--epochs", "1", "--batch-size", "16"]
    monkeypatch.setattr(sys, "argv", ["x", "train", *common, *short])
    train_cell_graph.main()
    report = tmp_path / "report.json"
    small = ["--test-scenes", "16", "--candidates", "128", "--report", str(report)]
    monkeypatch.setattr(sys, "argv", ["x", "evaluate", *common, *small])
    train_cell_graph.main()
    assert report.exists()
    # The test scenes must be exactly what the training generator yields for the other seed.
    expected = cell_scene.simulate_cell_dataset(16, train_cell_graph.TEST_SEED, sequence_length=50)
    with np.load(tmp_path / "run" / "cache" / "test_16_50.npz") as data:
        for key, value in expected.items():
            np.testing.assert_array_equal(data[key], value)


def test_noisy_run_reports_the_networks_trained_without_noise(tmp_path, monkeypatch):
    root = ["--root", str(tmp_path / "run"), "--workers", "2", "--threads", "1"]
    short = ["--scenes", "60", "--epochs", "1", "--batch-size", "16"]
    for noise in ("0", "0.05"):
        monkeypatch.setattr(sys, "argv", ["x", "train", *root, *short, "--noise", noise])
        train_cell_graph.main()
    assert (tmp_path / "run" / "noise_0.05" / "seed1" / "model.pt").exists()
    report = tmp_path / "report.json"
    small = ["--test-scenes", "30", "--candidates", "128", "--report", str(report)]
    monkeypatch.setattr(sys, "argv", ["x", "evaluate", *root, *small, "--noise", "0.05"])
    train_cell_graph.main()
    result = json.loads(report.read_text())
    assert result["noise"] == 0.05
    assert set(result["trained_without_noise"]) == {"kappa", "d_tau", "target_L"}
