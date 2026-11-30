import numpy as np
import pandas as pd
import pytest
import torch

from exp_postprocessing.infer_multitarget_trajectory import infer as infer_multitarget
from exp_postprocessing.infer_multitarget_trajectory import load_scene
from exp_postprocessing.infer_nk_trajectory import infer
from multitarget_model import (
    MAX_TARGETS,
    SUMMARY_INPUT_LENGTH,
    encode_observation,
    encode_summary,
    raw_input_length,
    simulate_dataset,
    simulate_scene,
)


def test_encoding_is_translation_and_target_order_invariant():
    times = np.array([0.0, 3.0, 5.0])
    positions = np.array([[10, 20], [11, 22], [12, 21]], dtype=float)
    targets = np.array([[15, 20], [10, 23], [12, 20]], dtype=float)
    x = encode_observation(times, positions, targets)
    shifted = encode_observation(times, positions + 7, targets[::-1] + 7)
    np.testing.assert_array_equal(x, shifted)
    assert x.shape == (raw_input_length(),)
    np.testing.assert_allclose(x[:3], [0, 0, 0])
    np.testing.assert_allclose(x[147:150], [2, 1, 1])
    target_features = x[150:].reshape(MAX_TARGETS, 3)
    np.testing.assert_allclose(target_features[:3], [[2, 0, 1], [0, 3, 1], [5, 0, 1]])
    np.testing.assert_array_equal(target_features[3:], np.zeros((2, 3)))


def test_one_and_five_target_masks():
    times = np.array([0, 1])
    positions = np.zeros((2, 2))
    for count in (1, 5):
        x = encode_observation(times, positions, np.ones((count, 2)))
        masks = x[150:].reshape(5, 3)[:, 2]
        np.testing.assert_array_equal(masks, [1] * count + [0] * (5 - count))


def test_parallel_simulations_are_deterministic_and_vary_by_index():
    theta = np.tile([2.0, 0.2, 3.0, 1.0], (10, 1))
    counts = np.tile(np.arange(1, 6), 2)
    serial = simulate_dataset(theta, counts, radius=80, seed=4, workers=1, chunk_size=2)
    parallel = simulate_dataset(theta, counts, radius=80, seed=4, workers=2, chunk_size=3)
    np.testing.assert_array_equal(serial, parallel)
    assert np.isfinite(serial).all()
    np.testing.assert_array_equal(serial[:, 150:].reshape(-1, 5, 3)[:, :, 2].sum(axis=1), counts)
    assert not np.array_equal(serial[0], serial[5])


def test_physical_simulations_are_reproducible_across_worker_counts():
    theta = np.tile([2.0, 0.2, 20.0, 1.0], (5, 1))
    counts = np.arange(1, 6)
    options = {
        "radius": 80,
        "seed": 4,
        "target_L_mode": "physical_length",
        "turn_bias_mode": "wrapped",
    }
    serial = simulate_dataset(theta, counts, workers=1, **options)
    parallel = simulate_dataset(theta, counts, workers=2, **options)
    legacy = simulate_dataset(theta, counts, radius=80, seed=4)
    np.testing.assert_array_equal(serial, parallel)
    assert not np.array_equal(serial, legacy)


@pytest.mark.parametrize(
    ("times", "positions", "targets", "radius"),
    [
        ([0, 0], [[0, 0], [1, 0]], [[0, 0]], 80),
        ([0, 1], [[0, 0], [1, 0]], [], 80),
        ([0, 1], [[0, 0], [1, 0]], [[0, 0]] * 6, 80),
        ([0, 1], [[0, 0], [1, 0]], [[81, 0]], 80),
        ([0, 1], [[0, 0], [float("nan"), 0]], [[0, 0]], 80),
    ],
)
def test_encoding_rejects_invalid_scenes(times, positions, targets, radius):
    with pytest.raises(ValueError):
        encode_observation(np.array(times), np.array(positions), np.array(targets), radius=radius)


def test_scene_loader_uses_shared_coordinate_frame(tmp_path):
    trajectory = tmp_path / "trajectory.csv"
    targets = tmp_path / "targets.csv"
    pd.DataFrame({"frame": [0, 1], "x": [10, 12], "y": [20, 20]}).to_csv(trajectory, index=False)
    pd.DataFrame({"x": [15], "y": [23]}).to_csv(targets, index=False)
    scene = load_scene(trajectory, targets, radius=80)
    assert scene.shape == (1, raw_input_length())
    torch.testing.assert_close(scene[0, 150:153], torch.tensor([5, 3, 1.0]))


def test_old_inference_rejects_multitarget_checkpoint(tmp_path):
    checkpoint = tmp_path / "model.pt"
    torch.save({"field_type": "multi_target_cancer"}, checkpoint)
    with pytest.raises(ValueError, match="infer_multitarget_trajectory"):
        infer(checkpoint, tmp_path / "unused.csv")


def test_summary_encoding_is_translation_rotation_and_target_order_invariant():
    times = np.linspace(0.0, 49.0, 20)
    angles = np.linspace(0.0, 1.4, 20)
    positions = np.column_stack((np.cumsum(np.cos(angles)), np.cumsum(np.sin(angles))))
    targets = np.array([[15.0, 20.0], [-5.0, 10.0], [22.0, -3.0]])

    baseline = encode_summary(times, positions, targets, radius=80.0)
    assert baseline.shape == (SUMMARY_INPUT_LENGTH,)
    assert np.isfinite(baseline).all()

    theta = 1.23
    rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    transformed = encode_summary(
        times * 2.0 + 10.0,
        (positions @ rot.T) + np.array([100.0, -50.0]),
        (targets[::-1] @ rot.T) + np.array([100.0, -50.0]),
        radius=80.0,
    )
    np.testing.assert_allclose(baseline, transformed, rtol=1e-5, atol=1e-5)


def test_summary_encoding_handles_stationary_and_minimal_paths():
    times = np.array([0.0, 1.0])
    positions = np.array([[5.0, 5.0], [5.0, 5.0]])
    targets = np.array([[5.0, 5.0]])
    feats = encode_summary(times, positions, targets, radius=80.0)
    assert feats.shape == (SUMMARY_INPUT_LENGTH,)
    assert np.isfinite(feats).all()


def test_summary_simulations_are_deterministic_across_workers():
    theta = np.tile([2.0, 0.2, 20.0, 1.0], (5, 1))
    counts = np.arange(1, 6)
    options = {
        "radius": 80,
        "seed": 4,
        "target_L_mode": "physical_length",
        "turn_bias_mode": "wrapped",
        "feature_mode": "summary",
    }
    serial = simulate_dataset(theta, counts, workers=1, **options)
    parallel = simulate_dataset(theta, counts, workers=2, **options)
    assert serial.shape == (5, SUMMARY_INPUT_LENGTH)
    np.testing.assert_array_equal(serial, parallel)


def test_summary_scene_loader_and_schema_validation(tmp_path):
    trajectory = tmp_path / "trajectory.csv"
    targets = tmp_path / "targets.csv"
    pd.DataFrame({"frame": [0, 1, 2], "x": [0.0, 1.0, 2.0], "y": [0.0, 0.5, 1.0]}).to_csv(
        trajectory, index=False
    )
    pd.DataFrame({"x": [10.0, 20.0], "y": [5.0, -3.0]}).to_csv(targets, index=False)
    scene = load_scene(trajectory, targets, radius=80, feature_mode="summary")
    assert scene.shape == (1, SUMMARY_INPUT_LENGTH)

    bad_ckpt = tmp_path / "bad.pt"
    torch.save(
        {
            "field_type": "multi_target_cancer",
            "input_length": 123,
            "sim_cfg": {"input_schema": "multitarget_summary_v1", "target_radius_um": 80.0},
        },
        bad_ckpt,
    )
    with pytest.raises(ValueError, match="incompatible multi-target input length"):
        infer_multitarget(bad_ckpt, trajectory, targets, sample_count=2, seed=1)


def test_configurable_sequence_length_summary_and_raw(tmp_path):
    theta = np.array([[2.0, 0.2, 20.0, 0.8], [3.0, 0.25, 10.0, 1.2]], dtype=np.float32)
    counts = np.array([1, 3])
    summary = simulate_dataset(
        theta,
        counts,
        radius=80,
        seed=9,
        target_L_mode="physical_length",
        turn_bias_mode="wrapped",
        feature_mode="summary",
        sequence_length=400,
    )
    assert summary.shape == (2, SUMMARY_INPUT_LENGTH)
    assert np.isfinite(summary).all()

    raw = simulate_dataset(
        theta,
        counts,
        radius=80,
        seed=9,
        target_L_mode="physical_length",
        turn_bias_mode="wrapped",
        feature_mode="raw",
        sequence_length=120,
    )
    assert raw.shape == (2, raw_input_length(120))
    assert np.isfinite(raw).all()

    trajectory = tmp_path / "traj.csv"
    targets = tmp_path / "targ.csv"
    pd.DataFrame({"frame": [0, 1, 2], "x": [0.0, 1.0, 2.0], "y": [0.0, 0.5, 1.0]}).to_csv(
        trajectory, index=False
    )
    pd.DataFrame({"x": [10.0], "y": [5.0]}).to_csv(targets, index=False)
    loaded = load_scene(trajectory, targets, radius=80, feature_mode="raw", sequence_length=120)
    assert loaded.shape == (1, raw_input_length(120))


def test_flattened_nsf_save_and_load_roundtrip(tmp_path):
    from sbi.neural_nets import posterior_nn
    from sbi.utils import BoxUniform

    from restartNetwork import load_posterior_flattened, save_posterior_flattened

    prior = BoxUniform(torch.zeros(4), torch.ones(4))
    builder = posterior_nn(model="nsf", z_score_x="independent")
    flow = builder(torch.rand(8, 4), torch.rand(8, SUMMARY_INPUT_LENGTH))
    ckpt = save_posterior_flattened(
        tmp_path,
        prior,
        flow,
        input_length=SUMMARY_INPUT_LENGTH,
        field_type="multi_target_cancer",
        sim_cfg={"input_schema": "multitarget_summary_v1", "target_radius_um": 80.0},
        density_estimator_type="nsf",
    )
    posterior = load_posterior_flattened(ckpt, prior)
    loaded_flow = posterior.potential_fn.posterior_estimator
    with torch.no_grad():
        x = torch.zeros(1, SUMMARY_INPUT_LENGTH)
        theta = torch.full((1, 4), 0.5)
        torch.testing.assert_close(
            flow.eval().log_prob(theta.unsqueeze(0), x),
            loaded_flow.eval().log_prob(theta.unsqueeze(0), x),
        )


def test_scene_simulation_matches_the_dataset_and_walks_share_targets():
    theta = np.array([[2.0, 0.2, 20.0, 0.8], [3.0, 0.25, 10.0, 1.2]], dtype=np.float32)
    options = {"radius": 80, "target_L_mode": "physical_length", "turn_bias_mode": "wrapped"}
    raw = simulate_dataset(theta, [2, 3], seed=9, feature_mode="raw", **options)
    for index, count in enumerate((2, 3)):
        path, targets = simulate_scene(theta[index], count, 9, index, **options)
        times = np.arange(50.0)
        positions = np.column_stack([np.interp(times, path.t, axis) for axis in (path.x, path.y)])
        np.testing.assert_array_equal(encode_observation(times, positions, targets), raw[index])
        first, same = (simulate_scene(theta[0], count, 9, index, walk=w, **options) for w in (0, 1))
        np.testing.assert_array_equal(first[1], targets)
        np.testing.assert_array_equal(same[1], targets)
        assert not np.array_equal(first[0].x[:5], same[0].x[:5])
