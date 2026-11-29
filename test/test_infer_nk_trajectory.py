import pandas as pd
import pytest

from exp_postprocessing.infer_nk_trajectory import load_observation


def test_load_observation_resamples_pair_to_model_length(tmp_path):
    path = tmp_path / "observations.csv"
    pd.DataFrame(
        [
            {"pair_id": "pair_001", "frame": 0, "time_s": 0, "x_translated": 1, "y_translated": 2},
            {"pair_id": "pair_001", "frame": 1, "time_s": 1, "x_translated": 3, "y_translated": 4},
            {"pair_id": "pair_001", "frame": 2, "time_s": 2, "x_translated": 5, "y_translated": 6},
        ]
    ).to_csv(path, index=False)

    pair_id, observation = load_observation(path, pair_id="pair_001", sequence_length=4)

    assert pair_id == "pair_001"
    assert observation.shape == (1, 4, 3)
    assert observation[0, 0, 2].item() == pytest.approx(0.0)
    assert observation[0, -1, 0].item() == pytest.approx(5.0)
