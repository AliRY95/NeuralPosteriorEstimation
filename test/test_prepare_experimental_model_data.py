import pandas as pd
import pytest

from exp_postprocessing.prepare_experimental_model_data import transform_pair


def test_target_centered_initial_position_is_negative_x_axis():
    pair = pd.DataFrame(
        {
            "pair_id": ["p", "p"],
            "frame": [0, 1],
            "time_s": [0.0, 180.0],
            "relative_x_um": [3.0, 4.0],
            "relative_y_um": [4.0, 4.0],
        }
    )
    result = transform_pair(pair, window=4)
    assert result.iloc[0].x_relative_um == pytest.approx(-5.0)
    assert result.iloc[0].y_relative_um == pytest.approx(0.0)
