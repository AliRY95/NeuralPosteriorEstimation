import numpy as np
import torch

from simulator_trajectory import Trajectory
from train_experimental_model import simulate_batch


def test_training_sequence_includes_initial_position(monkeypatch):
    trajectory = Trajectory(
        t=np.array([0.0, 50.0]),
        x=np.array([-5.0, 45.0]),
        y=np.array([0.0, 100.0]),
        segment_angles=np.array([0.0]),
    )
    monkeypatch.setattr("train_experimental_model.simulate_population", lambda *args: [trajectory])
    observations = simulate_batch(
        torch.tensor([[2.0, 0.2, 4.0, 1.0]]),
        np.array([5.0]),
        {
            "T_max": 50.0,
            "seed": 123,
        },
    )
    assert observations.shape == (1, 50, 3)
    torch.testing.assert_close(observations[0, 0], torch.tensor([-5.0, 0.0, 0.0]))
    torch.testing.assert_close(observations[0, -1], torch.tensor([45.0, 100.0, 1.0]))
