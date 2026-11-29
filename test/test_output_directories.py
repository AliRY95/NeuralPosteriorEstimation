import sys
from pathlib import Path

import pandas as pd
import torch

from exp_postprocessing import experimental_trajectories, plot_nk_observations
from exp_postprocessing import prepare_experimental_model_data as model_data
from test.posterior_test import plot_accuracy_results, plot_mfpt_results


def test_extraction_defaults_to_experimental_data(tmp_path, monkeypatch):
    source = tmp_path / "input.nd2"
    source.touch()
    outputs = []
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["extract", str(source)])
    monkeypatch.setattr(
        experimental_trajectories,
        "extract_file",
        lambda input_path, output_path, **kwargs: outputs.append(output_path) or 0,
    )
    experimental_trajectories.main()
    assert outputs == [Path("experimental_data/cleaned/input.csv")]


def test_model_data_default_output_is_ignored_directory(tmp_path, monkeypatch):
    source = tmp_path / "input.csv"
    pd.DataFrame(
        {
            "pair_id": ["pair_001", "pair_001"],
            "frame": [0, 1],
            "time_s": [0, 180],
            "relative_x_um": [2.0, 1.0],
            "relative_y_um": [0.0, 0.0],
        }
    ).to_csv(source, index=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["prepare", str(source), "--window", "3"])
    model_data.main()
    result = pd.read_csv(tmp_path / "experimental_data" / "experimental_model_data.csv")
    assert len(result) == 3


def test_experimental_plots_default_to_plot_directory(tmp_path, monkeypatch):
    source = tmp_path / "observations.csv"
    pd.DataFrame(
        [
            {"pair_id": "pair_001", "frame": 0, "x_translated": 0.0, "y_translated": 0.0},
            {"pair_id": "pair_001", "frame": 1, "x_translated": 1.0, "y_translated": 1.0},
        ]
    ).to_csv(source, index=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["plot", str(source)])
    plot_nk_observations.main()
    assert len(list((tmp_path / "plot" / "experimental").glob("*.png"))) == 2


def test_evaluation_plots_default_to_plot_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    values = torch.tensor([[1.0, 2.0], [2.0, 3.0]])
    estimates = [torch.tensor([1.1, 2.1]), torch.tensor([2.1, 3.1])]
    uncertainty = [torch.tensor([0.1, 0.1]), torch.tensor([0.1, 0.1])]
    plot_accuracy_results("data/results.csv", values, estimates, uncertainty, 2)
    plot_mfpt_results("data/results.csv", [1, 2], [1.1, 2.1], [0.1, 0.1])
    assert {path.name for path in (tmp_path / "plot").glob("*.pdf")} == {
        "accuracy_plot_kappa.pdf",
        "accuracy_plot_d_tau.pdf",
        "accuracy_plot_mfpt.pdf",
    }
    assert not (tmp_path / "data").exists()
