import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

CODE_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "module",
    [
        "exp_postprocessing.experimental_trajectories",
        "exp_postprocessing.select_single_target_pairs",
        "exp_postprocessing.prepare_nk_observations",
        "exp_postprocessing.plot_nk_observations",
        "exp_postprocessing.prepare_experimental_model_data",
        "exp_postprocessing.infer_nk_trajectory",
        "exp_postprocessing.infer_multitarget_trajectory",
        "exp_postprocessing.compare_experimental_mfpt",
        "exp_postprocessing.check_tracks",
        "test.validate_multitarget",
        "test.compare_single_target_models",
        "train_multitarget_model",
        "train_gnn_comparison",
        "train_cell_graph",
        "information_limits",
        "myNPE",
    ],
)
def test_module_command_help(module):
    result = subprocess.run(
        [sys.executable, "-m", module, "--help"],
        cwd=CODE_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout.lower()


def test_prepare_model_data_module_writes_output(tmp_path):
    source = tmp_path / "input.csv"
    output = tmp_path / "output.csv"
    pd.DataFrame(
        {
            "pair_id": ["pair_001", "pair_001"],
            "frame": [0, 1],
            "time_s": [0, 180],
            "relative_x_um": [2.0, 1.0],
            "relative_y_um": [0.0, 0.0],
        }
    ).to_csv(source, index=False)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "exp_postprocessing.prepare_experimental_model_data",
            str(source),
            "-o",
            str(output),
            "--window",
            "3",
        ],
        cwd=CODE_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    result = pd.read_csv(output)
    assert result["pair_id"].tolist() == ["pair_001"] * 3
    assert result["x_relative_um"].iloc[0] == pytest.approx(-2.0)
    assert result["x_relative_um"].iloc[-1] == pytest.approx(-1.0)
