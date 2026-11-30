import sys

import pandas as pd
import pytest

from exp_postprocessing import compare_experimental_mfpt as comparison


def test_times_use_the_observed_window_not_the_camera_interval(tmp_path, monkeypatch):
    # 25 camera frames of 180 s are a 4320 s window. The model calls that 50 units.
    frames = 50
    observations = pd.DataFrame(
        {
            "pair_id": "pair_001",
            "frame_index": range(frames),
            "x_relative_um": -5.0,
            "y_relative_um": 0.0,
            "initial_distance_um": 5.0,
            "frame_interval_s": 180.0,
            "duration_s": 4320.0,
        }
    )
    values = {"kappa": 2.0, "d_tau": 0.2, "target_L": 10.0, "s": 1.0}
    summary = pd.DataFrame(
        [{"pair_id": "pair_001", "parameter": k, "mean": v} for k, v in values.items()]
    )
    paths = {name: tmp_path / f"{name}.csv" for name in ("observations", "summary", "output")}
    observations.to_csv(paths["observations"], index=False)
    summary.to_csv(paths["summary"], index=False)
    result = {"mfpt": 10.0, "mfpt_capped": 20.0, "arrival_fraction": 0.5}
    monkeypatch.setattr(comparison, "mean_first_passage_time", lambda *a, **k: result)
    argv = ["compare", "--observations", str(paths["observations"])]
    argv += ["--summary", str(paths["summary"]), "-o", str(paths["output"])]
    monkeypatch.setattr(sys, "argv", argv)
    comparison.main()
    (row,) = pd.read_csv(paths["output"]).to_dict("records")
    assert row["seconds_per_simulation_unit"] == pytest.approx(86.4)
    assert row["simulated_mfpt_s"] == pytest.approx(864.0)
    assert row["simulated_mfpt_capped_s"] == pytest.approx(1728.0)
