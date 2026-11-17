import numpy as np
import torch

from simulator_trajectory import simulate_population


def theta_dict_from_params(params, field_type: str) -> dict:
    """Map a flat [kappa, d_tau, (target_L)] vector to the simulator's theta dict."""
    if field_type == "cancer":
        return {
            "kappa": float(params[0]),
            "d_tau": float(params[1]),
            "target_L": float(params[2]),
        }
    return {
        "kappa": float(params[0]),
        "d_tau": float(params[1]),
    }


def simulation_rngs(seed: int | None) -> tuple[np.random.Generator, np.random.Generator]:
    """Create reproducible, separate streams for training and evaluation."""
    training_seed, evaluation_seed = np.random.SeedSequence(seed).spawn(2)
    return np.random.default_rng(training_seed), np.random.default_rng(evaluation_seed)


def simulator_trajectory(
    theta: torch.Tensor,
    sim_cfg: dict,
    *,
    rng: np.random.Generator | None = None,
) -> torch.Tensor:
    """
    Simulate raw trajectories for a batch of parameters.

    theta: (N, 2) or (N, 3), depending on the field.
    sim_cfg: dict forwarded to simulate_population.
    rng: shared stream for the batch; if omitted, initialized from sim_cfg's seed.

    Returns: torch.Tensor of shape (N, T, 3) with [x(t), y(t), t_norm] per theta.
    """
    field = sim_cfg.get("field_type", "linear")
    theta = theta.reshape(-1, 3) if field == "cancer" else theta.reshape(-1, 2)

    T_max = float(sim_cfg.get("T_max", 100.0))
    M = int(np.floor(T_max))
    # normalized time 0..1 (length M)
    t_norm = np.linspace(1.0, float(M), M, dtype=np.float32)
    t_norm = t_norm / float(M)

    traces = []
    if rng is None:
        rng = np.random.default_rng(sim_cfg.get("seed"))
    for params in theta:
        sim_theta = theta_dict_from_params(params, field)

        # series: angle deltas per timestep (length T)
        traj = simulate_population(sim_theta, sim_cfg, rng=rng)
        tr = traj[0].interpolate_to_integers(T_max)
        # stack into (M, 3): x, y, t_norm
        arr = np.stack(
            [tr.x.astype(np.float32), tr.y.astype(np.float32), t_norm],
            axis=-1,
        )
        traces.append(torch.from_numpy(arr))

    return torch.stack(traces)
