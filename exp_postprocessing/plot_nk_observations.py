"""Plot translated NK-only trajectories around the fixed simulator target."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_trajectories(
    input_path: Path,
    output_dir: Path,
    *,
    target_x: float = 1.0001,
    target_y: float = 1.0001,
) -> tuple[Path, Path]:
    """Write an all-pairs overlay and a per-pair panel plot."""
    data = pd.read_csv(input_path)
    required = {"pair_id", "x_translated", "y_translated"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Observation CSV is missing columns: {sorted(missing)}")
    if data.empty:
        raise ValueError("Observation CSV contains no trajectories")

    output_dir.mkdir(parents=True, exist_ok=True)
    pairs = list(data.groupby("pair_id", sort=True))
    colors = plt.get_cmap("tab20").resampled(max(len(pairs), 1))

    overlay_path = output_dir / "nk_trajectories_overlay.png"
    fig, ax = plt.subplots(figsize=(9, 8))
    for index, (pair_id, pair) in enumerate(pairs):
        pair = pair.sort_values("frame")
        color = colors(index)
        ax.plot(
            pair["x_translated"],
            pair["y_translated"],
            color=color,
            linewidth=1.5,
            alpha=0.85,
            label=pair_id,
        )
        ax.scatter(pair["x_translated"].iloc[0], pair["y_translated"].iloc[0], color=color, s=18)
        ax.scatter(
            pair["x_translated"].iloc[-1],
            pair["y_translated"].iloc[-1],
            color=color,
            s=35,
            marker="x",
        )
    ax.scatter(target_x, target_y, color="black", marker="*", s=180, label="fixed target")
    ax.set(
        title="Translated NK trajectories",
        xlabel="x (µm)",
        ylabel="y (µm)",
        aspect="equal",
    )
    ax.grid(alpha=0.25)
    ax.legend(loc="best", fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(overlay_path, dpi=180)
    plt.close(fig)

    columns = 3
    rows = (len(pairs) + columns - 1) // columns
    panel_path = output_dir / "nk_trajectories_by_pair.png"
    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(5 * columns, 4.5 * rows),
        squeeze=False,
    )
    all_x = data["x_translated"]
    all_y = data["y_translated"]
    limits = (
        min(float(all_x.min()), target_x),
        max(float(all_x.max()), target_x),
        min(float(all_y.min()), target_y),
        max(float(all_y.max()), target_y),
    )
    for index, (pair_id, pair) in enumerate(pairs):
        ax = axes[index // columns][index % columns]
        pair = pair.sort_values("frame")
        ax.plot(pair["x_translated"], pair["y_translated"], linewidth=1.8)
        ax.scatter(target_x, target_y, color="black", marker="*", s=110)
        ax.scatter(pair["x_translated"].iloc[0], pair["y_translated"].iloc[0], s=20)
        ax.scatter(pair["x_translated"].iloc[-1], pair["y_translated"].iloc[-1], s=35, marker="x")
        ax.set_title(f"{pair_id} ({len(pair)} frames)")
        ax.set(xlim=limits[:2], ylim=limits[2:], aspect="equal")
        ax.grid(alpha=0.25)
    for ax in axes.flat[len(pairs) :]:
        ax.set_visible(False)
    fig.suptitle("NK trajectories by selected pair", y=0.995)
    fig.tight_layout()
    fig.savefig(panel_path, dpi=180)
    plt.close(fig)
    return overlay_path, panel_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("-o", "--output-dir", type=Path, default=Path("plot/experimental"))
    args = parser.parse_args()
    overlay, panels = plot_trajectories(args.input, args.output_dir)
    print(f"Wrote {overlay}")
    print(f"Wrote {panels}")


if __name__ == "__main__":
    main()
