"""Graph embedding of a multi-target scene, used as the embedding net of an sbi posterior.

The input is the raw encoding of ``multitarget_model.encode_observation``: 50 NK samples
``(x, y, t)`` followed by five target slots ``(x, y, present)``. The module turns it into a graph
whose features do not change under rotation, translation or target reordering:

* one node per NK step that has an incoming heading (48 nodes): step lengths and the turn;
* one edge from every present target to every step node: distance and the target's bearing
  relative to the incoming and outgoing headings.

Edges are aggregated over targets (sum, attention and learned distance-weighted directions, which
mirrors how the simulator superposes sources). The step nodes then exchange messages along the
trajectory chain, and are pooled over time.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from multitarget_model import MAX_TARGETS, SEQUENCE_LENGTH, SUMMARY_REFERENCE_LENGTHS

RADIUS = 80.0
NODE_FEATURES = 7
EDGE_FEATURES = 5 + len(SUMMARY_REFERENCE_LENGTHS) + 2


def walk_features(nk: torch.Tensor, targets: torch.Tensor, present: torch.Tensor):
    """Features of walks (B, time, 2) among targets (B, slots, 2) with a 0/1 presence mask.

    Returns node (B, T, 7) and edge (B, T, slots, 11) features, and the speed scale (B,). The
    longest step estimates the speed: an interval without a turn is covered in a straight line at
    full speed. Step lengths are divided by it, so the turning information does not depend on s.
    """
    step = nk[:, 1:] - nk[:, :-1]
    length = step.norm(dim=-1)
    heading = step / length.clamp_min(1e-8).unsqueeze(-1)
    before, after = heading[:, :-1], heading[:, 1:]
    turn_cos = (before * after).sum(-1)
    turn_sin = before[..., 0] * after[..., 1] - before[..., 1] * after[..., 0]
    speed = length.amax(dim=1).clamp_min(1e-6)
    relative = length / speed[:, None]
    len_before, len_after = relative[:, :-1], relative[:, 1:]
    nodes = torch.stack(
        (
            len_before,
            len_after,
            torch.log(len_before + 1e-2),
            torch.log(len_after + 1e-2),
            turn_cos,
            turn_sin,
            torch.log(speed)[:, None].expand_as(turn_cos),
        ),
        dim=-1,
    )

    position = nk[:, 1:-1]  # where the turn from `before` to `after` happens
    offset = targets[:, None] - position[:, :, None]
    distance = offset.norm(dim=-1)
    unit = offset / distance.clamp_min(1e-8).unsqueeze(-1)

    def bearing(direction):
        direction = direction[:, :, None, :]
        cos = (direction * unit).sum(-1)
        sin = direction[..., 0] * unit[..., 1] - direction[..., 1] * unit[..., 0]
        return cos, sin

    cos_in, sin_in = bearing(before)
    cos_out, sin_out = bearing(after)
    radial = [torch.exp(-distance / ref) for ref in SUMMARY_REFERENCE_LENGTHS]
    edges = torch.stack(
        (
            cos_in,
            sin_in,
            cos_out,
            sin_out,
            cos_out - cos_in,
            *radial,
            torch.log1p(distance) / 4.0,
            distance / RADIUS,
        ),
        dim=-1,
    )
    return nodes, edges * present[:, None, :, None], speed


def graph_features(x: torch.Tensor, sequence_length: int = SEQUENCE_LENGTH):
    """:func:`walk_features` of the raw encoding, with the target mask (B, 5)."""
    nk = x[:, : sequence_length * 3].reshape(len(x), sequence_length, 3)[..., :2]
    slots = x[:, sequence_length * 3 :].reshape(len(x), MAX_TARGETS, 3)
    present = slots[..., 2]
    nodes, edges, speed = walk_features(nk, slots[..., :2], present)
    return nodes, edges, present, speed


def mlp(inputs: int, hidden: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(inputs, hidden), nn.GELU(), nn.Linear(hidden, outputs))


class ChainBlock(nn.Module):
    """Residual message passing between neighbouring steps of the trajectory."""

    def __init__(self, hidden: int):
        super().__init__()
        self.norm = nn.LayerNorm(hidden)
        self.conv = nn.Conv1d(hidden, hidden, kernel_size=5, padding=2)
        self.out = nn.Linear(hidden, hidden)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        message = self.conv(self.norm(h).transpose(1, 2)).transpose(1, 2)
        return h + self.out(F.gelu(message))


class SceneGraphNet(nn.Module):
    def __init__(
        self,
        hidden: int = 64,
        out: int = 64,
        heads: int = 4,
        chain_layers: int = 3,
        sequence_length: int = SEQUENCE_LENGTH,
    ):
        super().__init__()
        self.sequence_length = sequence_length
        self.edge = mlp(NODE_FEATURES + EDGE_FEATURES, hidden, hidden)
        self.attention = nn.Linear(hidden, 1)
        # Direction heads weight targets by distance only, like Q * K1(r / L) in the simulator.
        self.direction_weight = mlp(len(SUMMARY_REFERENCE_LENGTHS) + 2, 32, heads)
        self.node = mlp(NODE_FEATURES + 2 * hidden + 4 * heads, hidden, hidden)
        self.chain = nn.ModuleList(ChainBlock(hidden) for _ in range(chain_layers))
        self.final_norm = nn.LayerNorm(hidden)
        self.readout = nn.Sequential(
            nn.Linear(3 * hidden + MAX_TARGETS, 2 * hidden),
            nn.GELU(),
            nn.Linear(2 * hidden, out),
            # Without this normalisation training is unstable and kappa is not learned.
            nn.LayerNorm(out),
        )

    @staticmethod
    def _unpack(values, scene, slot, batch: int, fill: float) -> torch.Tensor:
        """Scatter (pairs, T, F) values of present targets into dense (B, T, targets, F)."""
        _, steps, features = values.shape
        dense = values.new_full((batch, MAX_TARGETS, steps, features), fill)
        return dense.index_put((scene, slot), values).transpose(1, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lead = x.shape[:-1]
        x = x.reshape(-1, x.shape[-1])
        nodes, edges, present, speed = graph_features(x, self.sequence_length)
        batch = len(nodes)

        # Only present targets go through the edge networks; empty slots would be wasted work.
        scene, slot = present.nonzero(as_tuple=True)
        packed = edges[scene, :, slot]  # (present pairs, T, F)
        hidden = F.gelu(self.edge(torch.cat((nodes[scene], packed), dim=-1)))
        messages = self._unpack(hidden, scene, slot, batch, 0.0)
        total = messages.sum(dim=2)
        score = self._unpack(self.attention(hidden), scene, slot, batch, -1e9)
        attended = (torch.softmax(score, dim=2) * messages).sum(dim=2)

        logits = self.direction_weight(packed[..., 5:])
        weights = torch.softmax(self._unpack(logits, scene, slot, batch, -1e9), dim=2)
        # (cos_in, sin_in, cos_out, sin_out) of the weighted mean target direction per head.
        directions = torch.einsum("btjh,btjf->bthf", weights, edges[..., :4]).flatten(2)

        h = self.node(torch.cat((nodes, total / MAX_TARGETS, attended, directions), dim=-1))
        for block in self.chain:
            h = block(h)
        h = self.final_norm(h)
        count = F.one_hot(present.sum(1).long() - 1, MAX_TARGETS).to(h.dtype)
        spread = (h.var(1) + 1e-6).sqrt()
        pooled = torch.cat((h.mean(1), spread, h.amax(1), count), dim=-1)
        # The speed estimate bypasses the network so that its precision is not lost.
        scale = torch.stack((speed, torch.log(speed)), dim=-1)
        return torch.cat((self.readout(pooled), scale), dim=-1).reshape(*lead, -1)
