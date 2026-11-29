import numpy as np
import pandas as pd
import pytest

from exp_postprocessing.prepare_nk_observations import transform_pair


def test_transform_pair_places_target_at_fixed_position_and_computes_angles():
    common = {
        "pair_id": "pair_001",
        "cell_id": "cell",
        "cell_type": "target",
        "channel": 0,
        "channel_name": "channel",
    }
    pair = pd.DataFrame(
        [
            {**common, "pair_role": "target", "frame": 0, "time_s": 0, "x": 10, "y": 20},
            {**common, "pair_role": "NK", "frame": 0, "time_s": 0, "x": 13, "y": 24},
            {**common, "pair_role": "target", "frame": 1, "time_s": 1, "x": 11, "y": 20},
            {**common, "pair_role": "NK", "frame": 1, "time_s": 1, "x": 15, "y": 24},
        ]
    )

    result = transform_pair(pair)

    assert result.loc[0, "x_translated"] == pytest.approx(4.535634)
    assert result.loc[0, "y_translated"] == pytest.approx(-2.535433, abs=1e-5)
    assert result.loc[0, "distance_to_target_um"] == pytest.approx(5.0)
    assert result.loc[0, "bearing_from_target_rad"] == pytest.approx(-np.pi / 4)
    assert np.isnan(result.loc[0, "heading_rad"])
    expected_rotation = -np.pi / 4 - np.arctan2(4, 3)
    assert result.loc[1, "heading_rad"] == pytest.approx(expected_rotation)
