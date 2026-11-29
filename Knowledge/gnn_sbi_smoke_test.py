"""Smoke test: a graph neural network as the embedding net of an sbi NPE.

Purpose (see 10_gnn_and_sbi_investigation.md): check that a GNN can be plugged into sbi's posterior_nn
through `embedding_net`, train it briefly on simulated scenes, and sample a posterior. Also check that the
embedding does not depend on the order of the target slots.

No graph library is required: message passing is written with dense adjacency matrices, because
torch_geometric is not installed in the project environment.

Run from the repository root:  ../myEnv/bin/python Knowledge/gnn_sbi_smoke_test.py
Runtime: a few minutes on CPU. Not part of the test suite.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sbi.inference import NPE
from sbi.neural_nets import posterior_nn
from sbi.utils import BoxUniform
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from multitarget_model import MAX_TARGETS, SEQUENCE_LENGTH, simulate_dataset  # noqa: E402

LOW = np.array([1.0, 0.1, 1.0, 0.01], dtype=np.float32)
HIGH = np.array([4.0, 0.3, 80.0, 3.0], dtype=np.float32)
RADIUS = 80.0
N_NK = SEQUENCE_LENGTH
N_TG = MAX_TARGETS
N_NODES = N_NK + N_TG


class SceneGNN(nn.Module):
    """Two rounds of mean-aggregating message passing on a scene graph.

    Input: the raw encoding of `multitarget_model.encode_observation`, shape (..., 165):
    50 NK nodes (x, y, t), then 5 target nodes (x, y, present).
    Graph: NK nodes form a chain. Each present target is linked to every NK node and to every other
    present target. Absent targets are isolated and carry zero features.
    """

    def __init__(self, hidden: int = 32, out: int = 64):
        super().__init__()
        self.inp = nn.Linear(4, hidden)  # features: x/R, y/R, t or presence, type flag
        self.msg = nn.ModuleList([nn.Linear(hidden, hidden), nn.Linear(hidden, hidden)])
        self.upd = nn.ModuleList([nn.Linear(2 * hidden, hidden), nn.Linear(2 * hidden, hidden)])
        self.readout = nn.Sequential(nn.Linear(2 * hidden, out), nn.GELU(), nn.Linear(out, out))
        chain = torch.zeros(N_NODES, N_NODES)
        idx = torch.arange(N_NK - 1)
        chain[idx, idx + 1] = 1.0
        chain[idx + 1, idx] = 1.0
        self.register_buffer("chain", chain)
        self.register_buffer("type_flag", torch.cat([torch.zeros(N_NK), torch.ones(N_TG)]))
        self.register_buffer("no_self", 1.0 - torch.eye(N_TG))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lead = x.shape[:-1]
        x = x.reshape(-1, N_NK * 3 + N_TG * 3)
        batch = x.shape[0]
        nk = x[:, : N_NK * 3].reshape(batch, N_NK, 3)
        tg = x[:, N_NK * 3 :].reshape(batch, N_TG, 3)
        present = tg[..., 2]
        nodes = torch.cat([nk, tg], dim=1)
        feats = torch.cat(
            [nodes[..., :2] / RADIUS, nodes[..., 2:3], self.type_flag.expand(batch, -1).unsqueeze(-1)],
            dim=-1,
        )
        mask = torch.cat([torch.ones(batch, N_NK), present], dim=1)
        adj = self.chain.expand(batch, -1, -1).clone()
        adj[:, :N_NK, N_NK:] = present.unsqueeze(1)
        adj[:, N_NK:, :N_NK] = present.unsqueeze(2)
        adj[:, N_NK:, N_NK:] = present.unsqueeze(2) * present.unsqueeze(1) * self.no_self
        adj = adj * mask.unsqueeze(1) * mask.unsqueeze(2)
        deg = adj.sum(-1, keepdim=True).clamp_min(1.0)
        h = self.inp(feats) * mask.unsqueeze(-1)
        for msg, upd in zip(self.msg, self.upd):
            m = torch.bmm(adj, msg(h)) / deg
            h = F.gelu(upd(torch.cat([h, m], dim=-1))) * mask.unsqueeze(-1)
        nk_pool = h[:, :N_NK].mean(dim=1)
        tg_pool = (h[:, N_NK:] * present.unsqueeze(-1)).sum(dim=1) / present.sum(1, keepdim=True).clamp_min(1.0)
        out = self.readout(torch.cat([nk_pool, tg_pool], dim=-1))
        return out.reshape(*lead, -1)


def permute_targets(x: torch.Tensor, perm: torch.Tensor) -> torch.Tensor:
    """Reorder the five target slots (presence moves with each target)."""
    x = x.clone()
    tg = x[:, N_NK * 3 :].reshape(-1, N_TG, 3)[:, perm]
    x[:, N_NK * 3 :] = tg.reshape(x.shape[0], -1)
    return x


def main() -> None:
    torch.manual_seed(0)
    torch.set_num_threads(4)
    rng = np.random.default_rng(0)
    n_sim = 2000
    theta = rng.uniform(LOW, HIGH, size=(n_sim, 4)).astype(np.float32)
    counts = rng.integers(1, N_TG + 1, size=n_sim)
    x = simulate_dataset(
        theta,
        counts,
        radius=RADIUS,
        seed=1,
        workers=4,
        target_L_mode="physical_length",
        turn_bias_mode="wrapped",
        feature_mode="raw",
        sequence_length=N_NK,
    )
    print(f"simulated {n_sim} scenes, input shape {x.shape}")

    gnn = SceneGNN()
    x_t = torch.from_numpy(x)
    with torch.no_grad():
        perm = torch.randperm(N_TG)
        diff = (gnn(x_t[:8]) - gnn(permute_targets(x_t[:8], perm))).abs().max().item()
    print(f"max |embedding change| under target-slot permutation (untrained): {diff:.2e}")

    prior = BoxUniform(torch.tensor(LOW), torch.tensor(HIGH))
    # z_score_x must be "none": z-scoring would turn the 0/1 presence flags into other values.
    builder = posterior_nn(model="maf", embedding_net=gnn, z_score_x="none", z_score_y="independent")
    inference = NPE(prior=prior, density_estimator=builder)
    estimator = inference.append_simulations(torch.from_numpy(theta), x_t).train(
        training_batch_size=128, max_num_epochs=3, stop_after_epochs=3, show_train_summary=True
    )
    posterior = inference.build_posterior(estimator, sample_with="direct")
    samples = posterior.sample((500,), x=x_t[:1])
    print("posterior mean for the first scene:", samples.mean(0).numpy().round(3))
    print("true parameters for the first scene:", theta[0].round(3))
    print("posterior std:", samples.std(0).numpy().round(3))


if __name__ == "__main__":
    main()
