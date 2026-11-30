import numpy as np
import torch

from gnn_model import SceneGraphNet, graph_features
from multitarget_model import MAX_TARGETS, SEQUENCE_LENGTH, encode_observation


def _scene(n_targets, rotation=0.0, shift=(0.0, 0.0)):
    rng = np.random.default_rng(4)
    positions = np.cumsum(rng.normal(size=(SEQUENCE_LENGTH, 2)), axis=0)
    targets = rng.uniform(-30, 30, size=(n_targets, 2))
    c, s = np.cos(rotation), np.sin(rotation)
    matrix = np.array([[c, -s], [s, c]])
    positions = positions @ matrix.T + shift
    targets = targets @ matrix.T + shift
    times = np.arange(SEQUENCE_LENGTH, dtype=float)
    return torch.from_numpy(encode_observation(times, positions, targets))[None]


def test_embedding_is_rotation_and_translation_invariant():
    torch.manual_seed(0)
    net = SceneGraphNet().double().eval()
    first = net(_scene(3).double())
    moved = net(_scene(3, rotation=1.3, shift=(12.0, -7.0)).double())
    torch.testing.assert_close(first, moved, atol=1e-4, rtol=1e-4)


def test_embedding_ignores_target_slot_order_and_absent_slots():
    torch.manual_seed(0)
    net = SceneGraphNet().eval()
    x = _scene(3)
    start = SEQUENCE_LENGTH * 3
    shuffled = x.clone()
    slots = x[:, start:].reshape(1, MAX_TARGETS, 3)[:, [4, 2, 0, 3, 1]]
    shuffled[:, start:] = slots.reshape(1, -1)
    garbage = x.clone()
    garbage[0, start + 9 : start + 11] = 55.0  # coordinates of an absent slot
    torch.testing.assert_close(net(x), net(shuffled), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(net(x), net(garbage), atol=1e-5, rtol=1e-5)


def test_turn_and_bearing_share_a_sign_convention():
    # NK moves east then north (a left turn); the target lies to the north (left) at the turn.
    positions = np.zeros((SEQUENCE_LENGTH, 2))
    positions[1:, 0] = 1.0
    positions[2:, 1] = np.arange(1, SEQUENCE_LENGTH - 1)
    x = torch.from_numpy(
        encode_observation(
            np.arange(SEQUENCE_LENGTH, dtype=float), positions, np.array([[1.0, 5.0]])
        )
    )[None]
    nodes, edges, present, speed = graph_features(x)
    assert nodes[0, 0, 5] > 0.99  # turn_sin
    assert edges[0, 0, 0, 1] > 0.99  # sin of the bearing from the incoming heading
    assert present.sum() == 1
    assert speed.item() == 1.0


def test_gradients_are_finite_with_stationary_steps():
    net = SceneGraphNet()
    x = _scene(1)
    x[0, 3:6] = x[0, 0:3]  # a zero-length first step
    net(x).sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)


def test_frozen_walker_gives_finite_output_and_gradients():
    net = SceneGraphNet()
    x = _scene(2)
    x[0, 0 : SEQUENCE_LENGTH * 3 : 3] = 0.0
    x[0, 1 : SEQUENCE_LENGTH * 3 : 3] = 0.0
    out = net(x)
    out.sum().backward()
    assert out.isfinite().all()
    assert all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)
