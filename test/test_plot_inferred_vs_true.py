import sys

import numpy as np
import pytest

import plot_inferred_vs_true as plots
import train_cell_graph
import train_gnn_comparison as comparison


@pytest.fixture
def output(tmp_path, monkeypatch):
    monkeypatch.setattr(plots, "OUTPUT", tmp_path / "plots")
    return tmp_path / "plots"


def _argv(monkeypatch, *arguments):
    monkeypatch.setattr(sys, "argv", ["x", *map(str, arguments)])


def test_scene_figures_for_networks_with_and_without_noise(tmp_path, monkeypatch, output):
    small = ["--root", tmp_path, "--n-sim", 600, "--batch-size", 100, "--epochs", 1, "--workers", 1]
    for noise in ("0", "0.05"):
        for model in comparison.FEATURES:
            _argv(monkeypatch, "train", "--model", model, "--threads", 1, "--noise", noise, *small)
            comparison.main()
        _argv(
            monkeypatch, "--root", tmp_path, "--noise", noise, "--scenes", 8, "--per-count", 8,
            "--draws", 80, "--threads", 1, "--workers", 1,
        )  # fmt: skip
        plots.main()
    files = {path.name for path in output.glob("*.png")}
    for tag in ("noise_free", "noise0.05"):
        assert f"inferred_vs_true_multi_{tag}_with_speed.png" in files
        assert f"inferred_vs_true_single_{tag}_with_speed.png" in files
        assert f"intervals_{tag}_with_speed.png" in files
    # Predictions are cached next to the networks of their noise level.
    assert (tmp_path / "noise_0.05" / "predictions").exists()


def test_figures_without_a_trained_network_say_what_to_do(tmp_path, monkeypatch, output):
    _argv(monkeypatch, "--root", tmp_path, "--scenes", 4, "--per-count", 4, "--workers", 1)
    with pytest.raises(RuntimeError, match="no trained network"):
        plots.main()


def test_cell_graph_figure(tmp_path, monkeypatch, output):
    root = ["--root", tmp_path / "run", "--workers", 1, "--threads", 1, "--noise", 0]
    _argv(monkeypatch, "train", *root, "--scenes", 60, "--epochs", 1, "--batch-size", 16)
    train_cell_graph.main()
    _argv(monkeypatch, "--cells", *root, "--test-scenes", 60, "--candidates", 128)
    plots.main()
    assert (output / "cell_graph_noise_free.png").exists()


def test_density_panel_ignores_empty_bins(tmp_path):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    true = np.concatenate([np.full(6, 1.1), np.full(6, 3.9)])
    plots.density_panel(ax, true, true, 1.0, 4.0)
    # One point per percentile line and per filled bin: both bins at the ends of the range.
    line = ax.lines[2].get_xdata()
    assert len(line) == 2
    plt.close(fig)
