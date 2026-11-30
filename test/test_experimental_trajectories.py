import numpy as np
import pytest

from exp_postprocessing.experimental_trajectories import (
    Detection,
    Track,
    classify_tracks,
    detect_objects,
    link_detections,
)


def test_detect_objects_finds_bright_component():
    image = np.zeros((32, 32), dtype=np.float32)
    image[14:18, 19:23] = 100

    detections = detect_objects(image, frame=3, min_area=4, max_area=100, sigma=0)

    assert len(detections) == 1
    assert detections[0].frame == 3
    assert detections[0].x_px == pytest.approx(20.5, abs=0.5)
    assert detections[0].y_px == pytest.approx(15.5, abs=0.5)


def test_link_detections_tracks_motion_and_drops_short_tracks():
    detections = [
        [Detection(0, 0, 0, 10, 1), Detection(0, 20, 20, 10, 1)],
        [Detection(1, 1, 0, 10, 1), Detection(1, 21, 20, 10, 1)],
        [Detection(2, 2, 0, 10, 1), Detection(2, 22, 20, 10, 1)],
        [Detection(3, 3, 0, 10, 1)],
    ]

    tracks = link_detections(
        detections, channel=2, max_distance_px=3, min_track_length=4
    )

    assert len(tracks) == 1
    assert len(tracks[0].detections) == 4
    assert tracks[0].channel == 2


def test_classify_tracks_labels_most_mobile_as_nk():
    slow = Track(0, 1, [Detection(0, 0, 0, 1, 1), Detection(1, 1, 0, 1, 1)])
    fast = Track(0, 2, [Detection(0, 0, 0, 1, 1), Detection(1, 10, 0, 1, 1)])

    labels = classify_tracks([slow, fast], nk_fraction=0.5)

    assert labels == {"ch0_cell1": "target", "ch0_cell2": "NK"}


def test_labels_do_not_leak_between_channels_that_reuse_an_id():
    # Both channels have a track number 1. Only the fast one is an NK cell.
    fast = Track(0, 1, [Detection(0, 0, 0, 1, 1), Detection(1, 10, 0, 1, 1)])
    slow = Track(1, 1, [Detection(0, 0, 0, 1, 1), Detection(1, 1, 0, 1, 1)])

    labels = classify_tracks([fast, slow], nk_fraction=0.5)

    assert labels == {"ch0_cell1": "NK", "ch1_cell1": "target"}
    with pytest.raises(ValueError, match="unique"):
        classify_tracks([fast, fast])
