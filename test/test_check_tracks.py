import numpy as np
import pandas as pd

from exp_postprocessing.check_tracks import (
    compatible,
    measured_statistics,
    simulated_statistics,
    track_statistics,
)


def test_statistics_do_not_depend_on_scale_position_or_rotation():
    track = np.cumsum(np.random.default_rng(0).normal(size=(40, 2)), axis=0)
    c, s = np.cos(1.0), np.sin(1.0)
    moved = 3.0 * track @ np.array([[c, -s], [s, c]]).T + 7.0
    first, second = track_statistics(track), track_statistics(moved)
    for name in ("step_cosine", "speed_cv", "msd_exponent"):
        np.testing.assert_allclose(first[name], second[name], rtol=1e-9)


def test_straight_and_noisy_tracks_are_told_apart():
    line = np.column_stack((np.arange(40.0), np.zeros(40)))
    noise = np.random.default_rng(1).normal(size=(4000, 2))
    assert track_statistics(line)["step_cosine"] > 0.999
    assert abs(track_statistics(line)["msd_exponent"] - 2) < 1e-9
    assert -0.45 < track_statistics(noise)["step_cosine"] < -0.2
    assert abs(track_statistics(noise)["msd_exponent"]) < 0.05


def test_model_walks_pass_and_still_noisy_cells_fail():
    simulated = simulated_statistics(300)
    fresh = simulated_statistics(200, seed=1)
    assert compatible(fresh, simulated).mean() > 0.9
    rng = np.random.default_rng(2)
    noisy = [track_statistics(rng.normal(size=(50, 2))) for _ in range(50)]
    assert not compatible(pd.DataFrame(noisy), simulated).any()


def test_jumps_are_reported_with_their_change_in_appearance():
    frames = np.arange(30)
    data = pd.DataFrame(
        {
            "cell_id": "a",
            "cell_type": "NK",
            "frame": frames,
            "x": np.where(frames < 15, 0.0, 20.0) + 0.1 * frames,
            "y": 0.0,
            "area_px": np.where(frames < 15, 50.0, 100.0),
            "mean_intensity": 10.0,
        }
    )
    (row,) = measured_statistics(data).to_dict("records")
    assert row["jump_share"] > 0.8
    np.testing.assert_allclose(row["change_in_jumps"], np.log(2))
    np.testing.assert_allclose(row["change_otherwise"], 0.0)
