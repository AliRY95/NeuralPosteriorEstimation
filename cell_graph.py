"""Posterior network on a graph of cells, with the parameters as node outputs.

Nodes are cells. An NK node knows its track and outputs posteriors of its kappa and d_tau. A target
node knows its position and outputs a posterior of its decay length L. Edges link every NK cell to
every target. They carry the distance and the bearing of the target relative to the NK's heading, at
every recorded step, because the information is in how each turn relates to where the targets are at
that moment. They do not carry the field gradient, which depends on the unknown L.

The speed is not inferred: the longest recorded step measures it (see ``gnn_model``), and all
step lengths are divided by it.

Messages go from targets to the steps of each track, along the track, and from the steps back to the
targets, where the evidence of all NK cells is added up. This is done twice, so NK nodes can use
what was learned about the targets. Every posterior is a histogram over the prior range, which
represents a uniform prior exactly and cannot put probability outside it.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from cell_scene import LENGTH_HIGH, LENGTH_LOW, MAX_NK, MAX_TARGETS, NK_HIGH, NK_LOW
from gnn_model import EDGE_FEATURES, NODE_FEATURES, ChainBlock, mlp, walk_features

BINS = 32
# One row for each output: kappa and d_tau of NK nodes, L of target nodes.
OUTPUT_LOW = np.array([NK_LOW[0], NK_LOW[1], LENGTH_LOW])
OUTPUT_HIGH = np.array([NK_HIGH[0], NK_HIGH[1], LENGTH_HIGH])


class Packed:
    """Index lists of the present cells and of the NK-target edges in a padded batch."""

    def __init__(self, nk_mask: torch.Tensor, target_mask: torch.Tensor):
        self.scenes = len(nk_mask)
        self.nk_scene, self.nk_slot = nk_mask.nonzero(as_tuple=True)
        self.target_scene, self.target_slot = target_mask.nonzero(as_tuple=True)
        numbers = torch.full(target_mask.shape, -1, dtype=torch.long)
        numbers[self.target_scene, self.target_slot] = torch.arange(len(self.target_scene))
        self.edge_nk, self.edge_slot = target_mask[self.nk_scene].nonzero(as_tuple=True)
        self.edge_target = numbers[self.nk_scene[self.edge_nk], self.edge_slot]


def add_up(values: torch.Tensor, index: torch.Tensor, size: int) -> torch.Tensor:
    return values.new_zeros(size, *values.shape[1:]).index_add(0, index, values)


class CellLayer(nn.Module):
    """Targets to steps, along the track, and steps to targets."""

    def __init__(self, hidden: int, heads: int):
        super().__init__()
        self.edge = mlp(2 * hidden + EDGE_FEATURES, hidden, hidden)
        self.weight = mlp(hidden + EDGE_FEATURES - 5, 32, heads)
        self.step = mlp(2 * hidden + 4 * heads, hidden, hidden)
        self.chain = ChainBlock(hidden)
        self.reply = mlp(2 * hidden + EDGE_FEATURES, hidden, hidden)
        self.target = mlp(4 * hidden, hidden, hidden)
        self.target_norm = nn.LayerNorm(hidden)

    def forward(self, steps, edges, targets, packed: Packed):
        time = steps.shape[1]
        known = targets[packed.edge_target][:, None].expand(-1, time, -1)
        # Targets to steps: summed messages, and directions averaged with learned target weights.
        # The second has the form of the simulator's gradient, a weighted sum of directions.
        message = self.edge(torch.cat((steps[packed.edge_nk], edges, known), dim=-1))
        total = add_up(message, packed.edge_nk, len(steps)) / MAX_TARGETS
        weight = torch.exp(self.weight(torch.cat((edges[..., 5:], known), dim=-1)).clamp(-12, 12))
        norm = add_up(weight, packed.edge_nk, len(steps))
        pull = add_up(
            weight[..., None] * edges[..., None, :4], packed.edge_nk, len(steps)
        ) / norm.unsqueeze(-1)
        steps = steps + self.step(torch.cat((steps, total, pull.flatten(2)), dim=-1))
        steps = self.chain(steps)
        # Steps to targets: evidence of one track is its mean over time; tracks are added up.
        reply = self.reply(torch.cat((steps[packed.edge_nk], edges, known), dim=-1)).mean(dim=1)
        evidence = add_up(reply, packed.edge_target, len(targets))
        tracks = add_up(torch.ones_like(reply[:, :1]), packed.edge_target, len(targets))
        around = add_up(evidence, packed.target_scene, packed.scenes)[packed.target_scene]
        update = torch.cat((targets, evidence / MAX_NK, evidence / tracks, around / MAX_NK), dim=-1)
        return steps, self.target_norm(targets + self.target(update))


class CellGraphNet(nn.Module):
    def __init__(self, hidden: int = 64, heads: int = 4, layers: int = 2, bins: int = BINS):
        super().__init__()
        self.step_in = nn.Linear(NODE_FEATURES, hidden)
        self.target_in = nn.Parameter(torch.zeros(hidden))
        self.layers = nn.ModuleList(CellLayer(hidden, heads) for _ in range(layers))
        self.norm = nn.LayerNorm(hidden)
        self.nk_out = mlp(4 * hidden, 2 * hidden, 2 * bins)
        self.target_out = mlp(hidden, hidden, bins)
        self.bins = bins

    def forward(self, tracks, targets, nk_mask, target_mask):
        """Log probabilities: NK nodes (cells, 2, bins) and target nodes (cells, bins).

        Cells are listed scene by scene, in slot order. Absent cells are ignored.
        """
        packed = Packed(nk_mask, target_mask)
        of_cell = packed.nk_scene
        nodes, edges, _ = walk_features(
            tracks[of_cell, packed.nk_slot], targets[of_cell], target_mask[of_cell].to(tracks.dtype)
        )
        edges = edges[packed.edge_nk, :, packed.edge_slot]
        steps = self.step_in(nodes)
        target_nodes = self.target_in.expand(len(packed.target_scene), -1)
        for layer in self.layers:
            steps, target_nodes = layer(steps, edges, target_nodes, packed)
        steps = self.norm(steps)
        spread = (steps.var(1) + 1e-6).sqrt()
        # What an NK node can use about the targets is their average over the scene.
        count = add_up(torch.ones_like(target_nodes[:, :1]), packed.target_scene, packed.scenes)
        scene = add_up(target_nodes, packed.target_scene, packed.scenes) / count
        pooled = torch.cat((steps.mean(1), spread, steps.amax(1), scene[of_cell]), dim=-1)
        nk_logits = self.nk_out(pooled).reshape(-1, 2, self.bins)
        return F.log_softmax(nk_logits, -1), F.log_softmax(self.target_out(target_nodes), -1)


def bin_index(values: torch.Tensor, output: int, bins: int = BINS) -> torch.Tensor:
    low, high = OUTPUT_LOW[output], OUTPUT_HIGH[output]
    return ((values - low) / (high - low) * bins).long().clamp(0, bins - 1)


def information_gain(log_probs, nk_theta, lengths) -> dict[str, torch.Tensor]:
    """Per cell: log posterior density of the truth minus log prior density (0 = the prior)."""
    nk, target = log_probs
    uniform = np.log(nk.shape[-1])

    def gain(table, values, output):
        index = bin_index(values, output, table.shape[-1])
        return table.gather(-1, index[:, None])[:, 0] + uniform

    return {
        "kappa": gain(nk[:, 0], nk_theta[:, 0], 0),
        "d_tau": gain(nk[:, 1], nk_theta[:, 1], 1),
        "target_L": gain(target, lengths, 2),
    }


def summarise(log_probs: torch.Tensor, truth: torch.Tensor, output: int):
    """Posterior mean, and whether the central 90% interval contains the truth."""
    probability = log_probs.exp().double()
    bins = probability.shape[-1]
    edges = torch.linspace(OUTPUT_LOW[output], OUTPUT_HIGH[output], bins + 1, dtype=torch.double)
    mean = probability @ ((edges[1:] + edges[:-1]) / 2)
    below = F.pad(probability.cumsum(-1), (1, 0))
    # Probability below the truth, with the density constant inside each bin.
    position = (truth.double() - edges[0]) / (edges[-1] - edges[0]) * bins
    cell = position.long().clamp(0, bins - 1)
    rank = below.gather(-1, cell[:, None])[:, 0] + (position - cell) * probability.gather(
        -1, cell[:, None]
    ).squeeze(-1)
    return mean, (rank >= 0.05) & (rank <= 0.95)
