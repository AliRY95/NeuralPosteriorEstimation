import pandas as pd

from exp_postprocessing.select_single_target_pairs import find_pairs


def test_find_pairs_requires_stable_exclusive_target():
    rows = []
    for frame in range(5):
        rows.extend(
            [
                {"cell_id": "nk", "cell_type": "NK", "frame": frame, "x": 0.0, "y": 0.0},
                {
                    "cell_id": "target_a",
                    "cell_type": "target",
                    "frame": frame,
                    "x": 3.0,
                    "y": 0.0,
                },
                {
                    "cell_id": "target_b",
                    "cell_type": "target",
                    "frame": frame,
                    "x": 30.0,
                    "y": 0.0,
                },
            ]
        )

    pairs = find_pairs(
        pd.DataFrame(rows),
        radius_um=10.0,
        min_shared_frames=5,
        min_close_fraction=1.0,
        min_exclusive_fraction=1.0,
        min_identity_fraction=1.0,
    )

    assert len(pairs) == 1
    assert pairs[0].nk_id == "nk"
    assert pairs[0].target_id == "target_a"
