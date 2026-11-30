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


def test_shared_frames_counts_only_frames_with_that_target():
    nk = {"cell_id": "nk", "cell_type": "NK", "x": 0.0, "y": 0.0}
    brief = {"cell_id": "brief", "cell_type": "target", "x": 3.0, "y": 0.0}
    far = {"cell_id": "far", "cell_type": "target", "x": 90.0, "y": 0.0}
    rows = [{**cell, "frame": frame} for cell in (nk, far) for frame in range(10)]
    rows += [{**brief, "frame": frame} for frame in range(4)]
    loose = {name: 0.3 for name in ("min_close_fraction", "min_exclusive_fraction")}
    loose["min_identity_fraction"] = 0.3

    # `brief` is visible in 4 of the 10 frames in which the NK cell sees some target.
    (pair,) = find_pairs(pd.DataFrame(rows), radius_um=10.0, min_shared_frames=4, **loose)
    assert (pair.target_id, pair.shared_frames, pair.close_fraction) == ("brief", 4, 0.4)
    assert find_pairs(pd.DataFrame(rows), radius_um=10.0, min_shared_frames=5, **loose) == []
