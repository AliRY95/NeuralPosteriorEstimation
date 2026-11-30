"""Plots of inferred against true parameters, for simulated test scenes.

    python plot_inferred_vs_true.py               # summaries and graph network, noise-free
    python plot_inferred_vs_true.py --noise 0.01  # networks trained and tested with position noise
    python plot_inferred_vs_true.py --cells       # cell graph
    python plot_inferred_vs_true.py --cells --noise 0.01

Every panel shows the posterior mean (y) against the true value (x) for many scenes. The diagonal is
a perfect estimate; a flat band means that nothing was learned. The exact floor of the turns
(information_limits.py) is the best that can be done. Files go to plot/inferred_vs_true/.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap

import train_cell_graph as cells
import train_gnn_comparison as comparison
from cell_graph import OUTPUT_HIGH, OUTPUT_LOW
from posterior_scoring import score_posterior
from resumable import cached
from train_multitarget_model import HIGH, LOW

NAMES = ("kappa", "d_tau", "target_L", "s")
LABELS = {
    "kappa": r"$\kappa$ (turn concentration)",
    "d_tau": r"$d_\tau$ (turning bias)",
    "target_L": r"$L$ (decay length)",
    "s": r"$s$ (speed)",
}
# The palette of the figures: one hue for density, ink for text, a neutral line for the diagonal.
BLUE = ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1757ac", "#0e3d7e"]
DENSITY = LinearSegmentedColormap.from_list("density", BLUE)
INK, MUTED, GRID, AXIS, ORANGE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#f47230"
GRAPH, SUMMARY, FLOOR = "Graph network", "Summaries", "Exact floor (turns)"
OUTPUT = Path("plot/inferred_vs_true")


def style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=8, width=0.6)
    ax.set_axisbelow(True)


def density_panel(ax, true, estimate, low, high, bins=38) -> None:
    """Density of (true, inferred) points, the diagonal, and the median and 10-90% of inferred."""
    ax.hist2d(
        true, estimate, bins=bins, range=[[low, high], [low, high]], cmap=DENSITY, rasterized=True
    )
    ax.plot([low, high], [low, high], color=MUTED, linewidth=1.0)
    edges = np.linspace(low, high, 13)
    which = np.clip(np.digitize(true, edges) - 1, 0, len(edges) - 2)
    middle = (edges[:-1] + edges[1:]) / 2
    groups = [estimate[which == k] for k in range(len(middle))]
    filled = [k for k, group in enumerate(groups) if len(group) >= 5]
    for level, width in ((10, 1.0), (50, 2.2), (90, 1.0)):
        ax.plot(
            middle[filled],
            [np.percentile(groups[k], level) for k in filled],
            color=INK,
            linewidth=width,
        )
    ax.set_xlim(low, high)
    ax.set_ylim(low, high)
    ax.set_aspect("equal")
    style(ax)


def caption(ax, true, estimate, prior_mean: float, floor_rmse: float | None, best=False) -> None:
    """RMSE of the panel, and how much of the learnable variance (best row: the best possible)."""
    error = np.sqrt(np.mean((estimate - true) ** 2))
    text = f"RMSE {error:.3g}"
    if best:
        text += "   (best possible)"
    elif floor_rmse is not None and floor_rmse > 0:
        guess = np.sqrt(np.mean((prior_mean - true) ** 2))
        if guess**2 - floor_rmse**2 > 0.02 * guess**2:
            share = 100 * (guess**2 - error**2) / (guess**2 - floor_rmse**2)
            text += f"   learned {share:.0f}%"
        else:
            text += "   (nothing to learn)"
    ax.set_title(text, fontsize=9, color=INK, loc="left")


DENSITY_NOTE = (
    "Darker: more scenes. Thick line: median inferred value. Thin lines: 10th and 90th percentile. "
    "Diagonal: a perfect estimate."
)


def figure_of_panels(rows, columns, title, note=DENSITY_NOTE):
    fig, axes = plt.subplots(
        len(rows), len(columns), figsize=(3.1 * len(columns), 3.2 * len(rows) + 0.5), squeeze=False
    )
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, color=INK)
    top = 1 - 0.42 / fig.get_figheight()
    fig.text(0.01, top, note, fontsize=8.5, color=MUTED, va="top")
    for row, label in enumerate(rows):
        axes[row, 0].set_ylabel(f"{label}\n\ninferred", fontsize=9, color=INK)
    for column, name in enumerate(columns):
        axes[-1, column].set_xlabel(f"true {LABELS[name]}", fontsize=9, color=INK)
    return fig, axes


def save(fig, name: str) -> Path:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / f"{name}.png"
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.55 / fig.get_figheight()))
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)
    print(f"wrote {path}")
    return path


# ---- networks for one NK cell --------------------------------------------------------------------
def scenes_of(arrays: dict, per_count: int) -> np.ndarray:
    """Indices of the first ``per_count`` test scenes of every target count."""
    counts = arrays["counts"]
    return np.concatenate([np.flatnonzero(counts == c)[:per_count] for c in np.unique(counts)])


def posterior_of(args, model: str, inputs, theta, variant: str) -> dict[str, np.ndarray]:
    """Posterior means and 90% intervals of a trained network on the chosen scenes (cached)."""
    size = comparison.VARIANTS[variant]
    folder = comparison.root_of(args) / f"{model}_seed{args.seed}"
    path = (
        comparison.base_of(args)
        / "predictions"
        / f"{model}_{variant}_seed{args.seed}_{len(theta)}.npz"
    )

    def make():
        flow = comparison.load_flow(folder, inputs.shape[1], size, "cpu")
        result = score_posterior(
            flow, theta[:, :size], inputs, LOW[:size], HIGH[:size], draws=args.draws, seed=1
        )
        return {key: result[key] for key in ("mean", "lower", "upper")}

    return cached(path, make)


def scene_figures(args) -> list[Path]:
    """Figures for the summary and the graph network: density panels and intervals, by group."""
    data = {f: comparison.test_data(args, f) for f in ("raw", "summary")}
    floor = comparison.reference_data(args, data["raw"])
    keep = scenes_of(data["raw"], args.per_count)
    theta, counts = data["raw"]["theta"][keep], data["raw"]["counts"][keep]
    results = {}
    for model, features in comparison.FEATURES.items():
        if (comparison.root_of(args) / f"{model}_seed{args.seed}" / "model.pt").exists():
            results[model] = posterior_of(
                args, model, data[features]["x"][keep], theta, args.variant
            )
    if not results:
        raise RuntimeError("no trained network found; run ./run_gnn_comparison.sh first")
    floor_mean = floor["mean"][keep]
    names = NAMES[: comparison.VARIANTS[args.variant]]
    titles = {"multi": "2-5 targets", "single": "one target"}
    paths = []
    tag = f"noise{args.noise:g}" if args.noise else "noise_free"
    inferred = ", without s" if args.variant == "without_speed" else ""
    for group, mask in (("multi", counts >= 2), ("single", counts == 1)):
        rows = [("floor", FLOOR), *[(m, {"summary": SUMMARY, "gnn": GRAPH}[m]) for m in results]]
        title = f"Inferred against true, {titles[group]}, {tag.replace('_', '-')}{inferred}"
        fig, axes = figure_of_panels(
            [label for _, label in rows], list(names), f"{title} ({mask.sum()} scenes)"
        )
        for r, (key, _) in enumerate(rows):
            for c, name in enumerate(names):
                ax = axes[r, c]
                low, high = float(LOW[c]), float(HIGH[c])
                if key == "floor" and name == "s":
                    ax.axis("off")
                    ax.text(
                        0.5, 0.5, "read off the longest\nstep, no floor",
                        ha="center", va="center", color=MUTED, fontsize=9, transform=ax.transAxes,
                    )  # fmt: skip
                    continue
                estimate = floor_mean[:, c] if key == "floor" else results[key]["mean"][:, c]
                density_panel(ax, theta[mask, c], estimate[mask], low, high)
                bound = (
                    None
                    if name == "s"
                    else np.sqrt(np.mean((floor_mean[mask, c] - theta[mask, c]) ** 2))
                )
                best = key == "floor"
                caption(ax, theta[mask, c], estimate[mask], (low + high) / 2, bound, best)
        paths.append(save(fig, f"inferred_vs_true_{group}_{tag}_{args.variant}"))
    paths += interval_figure(args, results, theta, counts, names, tag, inferred)
    return paths


def interval_figure(args, results, theta, counts, names, tag, inferred) -> list[Path]:
    """Posterior means with 90% intervals for a few scenes, sorted by the true value."""
    rng = np.random.default_rng(5)
    candidates = np.flatnonzero(counts >= 2)
    chosen = rng.choice(candidates, size=min(70, len(candidates)), replace=False)
    rows = [(m, {"summary": SUMMARY, "gnn": GRAPH}[m]) for m in results]
    fig, axes = figure_of_panels(
        [label for _, label in rows],
        list(names),
        f"90% intervals of {len(chosen)} random scenes with 2-5 targets, "
        f"{tag.replace('_', '-')}{inferred}",
        "Dots: posterior means. Vertical lines: 90% intervals. Diagonal: a perfect estimate.",
    )
    several = counts >= 2
    for r, (model, _) in enumerate(rows):
        result = results[model]
        covered = (theta[:, : len(names)] >= result["lower"]) & (
            theta[:, : len(names)] <= result["upper"]
        )
        for c in range(len(names)):
            ax = axes[r, c]
            true = theta[chosen, c]
            estimate = result["mean"][chosen, c]
            lower, upper = result["lower"][chosen, c], result["upper"][chosen, c]
            inside = (true >= lower) & (true <= upper)
            for part, color in ((inside, BLUE[3]), (~inside, ORANGE)):
                ax.vlines(true[part], lower[part], upper[part], color=color, linewidth=1.4)
                ax.plot(true[part], estimate[part], "o", color=color, markersize=3.5)
            low, high = float(LOW[c]), float(HIGH[c])
            ax.plot([low, high], [low, high], color=MUTED, linewidth=1.0)
            ax.set_xlim(low, high)
            ax.set_ylim(low, high)
            ax.set_aspect("equal")
            style(ax)
            share = 100 * covered[several, c].mean()
            ax.set_title(
                f"all {several.sum()} scenes: {share:.0f}% covered",
                fontsize=9,
                color=INK,
                loc="left",
            )
    handles = [
        plt.Line2D([], [], color=BLUE[3], linewidth=2, label="interval contains the true value"),
        plt.Line2D([], [], color=ORANGE, linewidth=2, label="interval misses it"),
    ]
    fig.legend(handles=handles, loc="upper right", fontsize=9, frameon=False)
    return [save(fig, f"intervals_{tag}_{args.variant}")]


# ---- cell graph ----------------------------------------------------------------------------------
def cell_figures(args) -> list[Path]:
    args = SimpleNamespace(**{**vars(args), "samples": 50})
    raw = cells.dataset(args, "test", args.test_scenes, cells.TEST_SEED)
    floor = cells.floor_data(SimpleNamespace(**{**vars(args), "root": args.root}), raw)
    folder = cells.base_of(args) / f"seed{args.seed}"
    if not (folder / "model.pt").exists():
        raise RuntimeError("no trained cell graph found; run ./run_cell_graph.sh first")
    data = cells.as_tensors(raw)
    run = cells.predict(cells.load_network(folder), data)
    nk_mask, target_mask = raw["nk_mask"], raw["target_mask"]
    nk_count, target_count = nk_mask.sum(1), target_mask.sum(1)
    in_scene = np.nonzero(target_mask)[0]
    truth = {
        "kappa": raw["nk_theta"][nk_mask][:, 0],
        "d_tau": raw["nk_theta"][nk_mask][:, 1],
        "target_L": raw["lengths"][target_mask],
    }
    estimate = {name: run[name][0].numpy() for name in truth}
    best = {"kappa": floor["nk_mean"][:, 0], "d_tau": floor["nk_mean"][:, 1],
            "target_L": floor["length_mean"]}  # fmt: skip
    several = target_count[in_scene] >= 2
    panels = [
        ("kappa", np.ones(len(truth["kappa"]), bool), r"$\kappa$, all NK cells"),
        ("d_tau", np.ones(len(truth["d_tau"]), bool), r"$d_\tau$, all NK cells"),
        ("target_L", several & (nk_count[in_scene] == 1), "$L$, 1 NK cell, 2-5 targets"),
        ("target_L", several & (nk_count[in_scene] == 6), "$L$, 6 NK cells, 2-5 targets"),
    ]
    level = f"noise {args.noise:g}" if args.noise else "noise-free"
    fig, axes = figure_of_panels(
        [FLOOR, "Cell graph"], [p[0] for p in panels],
        f"Cell graph: inferred against true ({level}, {args.test_scenes} test scenes)",
    )  # fmt: skip
    for column, (name, mask, label) in enumerate(panels):
        k = NAMES.index(name)
        low, high = float(OUTPUT_LOW[k]), float(OUTPUT_HIGH[k])
        bound = np.sqrt(np.mean((best[name][mask] - truth[name][mask]) ** 2))
        for row, source in enumerate((best, estimate)):
            ax = axes[row, column]
            density_panel(ax, truth[name][mask], source[name][mask], low, high)
            caption(ax, truth[name][mask], source[name][mask], (low + high) / 2, bound, row == 0)
            ax.set_xlabel(f"true {LABELS[name]}" if row else "", fontsize=9, color=INK)
        axes[0, column].set_title(f"{label}\n{axes[0, column].get_title(loc='left')}", fontsize=9,
                                  color=INK, loc="left")  # fmt: skip
    return [save(fig, f"cell_graph_{level.replace(' ', '').replace('-', '_')}")]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--noise", type=float, default=0.0)
    parser.add_argument("--variant", choices=tuple(comparison.VARIANTS), default="with_speed")
    parser.add_argument("--cells", action="store_true", help="plot the cell graph")
    parser.add_argument("--seed", type=int, default=1, help="training seed of the network")
    parser.add_argument("--per-count", type=int, default=500, help="test scenes per target count")
    parser.add_argument("--test-scenes", type=int, default=3000, help="cell-graph test scenes")
    parser.add_argument("--candidates", type=int, default=8192, help="of the cell-graph floor")
    parser.add_argument("--draws", type=int, default=400)
    parser.add_argument("--scenes", type=int, default=1000, help="scenes in the cached test data")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--root", type=Path, default=None)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    default = "artifacts/cell_graph" if args.cells else "artifacts/gnn_comparison"
    args.root = args.root or Path(default)
    cell_figures(args) if args.cells else scene_figures(args)


if __name__ == "__main__":
    main()
