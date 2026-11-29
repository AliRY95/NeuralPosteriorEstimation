from pathlib import Path

import pandas as pd

from exp_postprocessing.plot_nk_observations import plot_trajectories


def test_plot_trajectories_writes_overlay_and_panels(tmp_path: Path):
    input_path = tmp_path / "observations.csv"
    pd.DataFrame(
        [
            {"pair_id": "pair_001", "frame": 0, "x_translated": 0.0, "y_translated": 0.0},
            {"pair_id": "pair_001", "frame": 1, "x_translated": 1.0, "y_translated": 1.0},
        ]
    ).to_csv(input_path, index=False)

    output_dir = tmp_path / "plots"
    overlay, panels = plot_trajectories(input_path, output_dir)

    assert overlay.exists()
    assert panels.exists()
