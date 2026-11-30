"""Train the cell-graph posterior and compare it with the exact floor.

    python train_cell_graph.py train
    python train_cell_graph.py evaluate        # writes data/cell_graph.json

Test scenes come from the generator of the training scenes, with another seed, so they have the same
distribution: the same priors, and every number of NK cells and targets equally often. Both are
recorded with position noise (``--noise``, relative to each NK cell's speed, 1% by default; 0 gives
noise-free tracks). Networks, data and reports of different noise levels are kept apart.

The floor is the exact posterior given every turn of every NK cell in the scene
(``information_limits.exact_cell_posterior``). The same network is also applied to the first NK cell
alone, which shows what pooling several tracks adds.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path

import numpy as np
import torch

from cell_graph import OUTPUT_HIGH, OUTPUT_LOW, CellGraphNet, information_gain, summarise
from cell_scene import (
    ALL_NK_COUNTS,
    ALL_TARGET_COUNTS,
    MAX_NK,
    draw_parameters,
    simulate_cell_dataset,
    simulate_cells,
)
from information_limits import exact_cell_posterior
from resumable import cached, configure_torch, fit, split, write_json

TRAIN_SEED, TEST_SEED = 811, 5_000_811
NAMES = ("kappa", "d_tau", "target_L")


def base_of(args) -> Path:
    """Folder of one noise level: the noise-free runs stay where they have always been."""
    return args.root if args.noise == 0 else args.root / f"noise_{args.noise:g}"


def dataset(args, name: str, scenes: int, seed: int) -> dict[str, np.ndarray]:
    path = base_of(args) / "cache" / f"{name}_{scenes}_{args.samples}.npz"
    return cached(
        path,
        lambda: simulate_cell_dataset(
            scenes,
            seed,
            sequence_length=args.samples,
            workers=args.workers,
            position_noise=args.noise,
        ),
    )


def as_tensors(data: dict[str, np.ndarray]) -> dict[str, torch.Tensor]:
    return {
        key: torch.from_numpy(value if value.dtype == bool else value.astype(np.float32))
        for key, value in data.items()
    }


def mirrored(batch: dict[str, torch.Tensor], generator) -> dict[str, torch.Tensor]:
    """Flip a random half of the scenes: the simulator has no preferred handedness."""
    sign = 1.0 - 2.0 * (torch.rand(len(batch["tracks"]), generator=generator) < 0.5).float()
    flip = torch.stack((torch.ones_like(sign), sign), dim=-1)
    return {
        **batch,
        "tracks": batch["tracks"] * flip[:, None, None],
        "targets": batch["targets"] * flip[:, None],
    }


def gains(model, batch) -> dict[str, torch.Tensor]:
    log_probs = model(*(batch[key] for key in ("tracks", "targets", "nk_mask", "target_mask")))
    return information_gain(
        log_probs, batch["nk_theta"][batch["nk_mask"]], batch["lengths"][batch["target_mask"]]
    )


def train(args) -> None:
    folder = base_of(args) / f"seed{args.seed}"
    if (folder / "result.json").exists():
        print(f"{folder.name}: already finished", flush=True)
        return
    configure_torch(args.threads)
    data = as_tensors(dataset(args, "train", args.scenes, TRAIN_SEED))
    fit_part, val_part = split(args.scenes, args.seed)
    torch.manual_seed(args.seed)
    model = CellGraphNet()

    def objective(batch):
        return -sum(value.mean() for value in gains(model, batch).values())

    def loss(index, generator):
        return objective(mirrored({key: value[index] for key, value in data.items()}, generator))

    def validation_loss():
        parts = val_part.split(256)
        total = [objective({k: v[p] for k, v in data.items()}).item() * len(p) for p in parts]
        return sum(total) / len(val_part)

    settings = {
        "seed": args.seed,
        "scenes": args.scenes,
        "samples": args.samples,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "epochs": args.epochs,
        "noise": args.noise,
    }
    fit(model, folder, settings, indices=fit_part, loss=loss, validation_loss=validation_loss)


def _floor(index, nk_theta, lengths, nk_mask, target_mask, samples, candidates):
    theta, truth = nk_theta[nk_mask], lengths[target_mask]
    paths, targets = simulate_cells(theta, truth, TEST_SEED, index, samples)
    return exact_cell_posterior(paths, targets, theta, truth, candidates=candidates)


def floor_data(args, data) -> dict[str, np.ndarray]:
    def make():
        columns = (data[key] for key in ("nk_theta", "lengths", "nk_mask", "target_mask"))
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows = list(
                pool.map(
                    _floor,
                    range(len(data["lengths"])),
                    *columns,
                    repeat(args.samples),
                    repeat(args.candidates),
                    chunksize=4,
                )
            )
        merged = {
            key: np.concatenate([row[key] for row in rows])
            for key in ("nk_mean", "nk_covered", "length_mean", "length_covered")
        }
        merged["length_mean_one_cell"] = np.concatenate([r["length_mean_one_cell"] for r in rows])
        merged["effective_candidates"] = np.array([r["effective_candidates"] for r in rows])
        return merged

    name = f"floor_{len(data['lengths'])}_{args.samples}_{args.candidates}.npz"
    return cached(args.root / "cache" / name, make)


def predict(model, data: dict[str, torch.Tensor]):
    """Means and 90% interval membership of kappa, d_tau (NK nodes) and L (target nodes)."""
    nk, target = [], []
    with torch.no_grad():
        for part in torch.arange(len(data["tracks"])).split(128):
            log_probs = model(
                *(data[key][part] for key in ("tracks", "targets", "nk_mask", "target_mask"))
            )
            nk.append(log_probs[0])
            target.append(log_probs[1])
    nk, target = torch.cat(nk), torch.cat(target)
    theta, lengths = data["nk_theta"][data["nk_mask"]], data["lengths"][data["target_mask"]]
    return {
        "kappa": summarise(nk[:, 0], theta[:, 0], 0),
        "d_tau": summarise(nk[:, 1], theta[:, 1], 1),
        "target_L": summarise(target, lengths, 2),
    }


def rmse(error: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(error))))


def load_network(folder: Path) -> CellGraphNet:
    model = CellGraphNet()
    checkpoint = torch.load(folder / "model.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval()


def evaluate(args) -> None:
    configure_torch(args.threads)
    scenes = args.test_scenes
    raw = dataset(args, "test", scenes, TEST_SEED)
    expected = draw_parameters(scenes, TEST_SEED, ALL_NK_COUNTS, ALL_TARGET_COUNTS)
    if not np.array_equal(raw["lengths"], expected["lengths"]):
        raise RuntimeError("cached test scenes were made with different settings")
    floor = floor_data(args, raw)
    data = as_tensors(raw)
    alone = {**data, "nk_mask": data["nk_mask"] & (torch.arange(MAX_NK) == 0)}

    folders = sorted(path.parent for path in base_of(args).glob("seed*/model.pt"))
    if not folders:
        raise RuntimeError("no trained model found")
    networks, networks_alone = [], []
    for folder in folders:
        model = load_network(folder)
        networks.append(predict(model, data))
        networks_alone.append(predict(model, alone))

    nk_mask, target_mask = raw["nk_mask"], raw["target_mask"]
    nk_scene, target_scene = np.nonzero(nk_mask)[0], np.nonzero(target_mask)[0]
    nk_count, target_count = nk_mask.sum(1), target_mask.sum(1)
    truth = {
        "kappa": raw["nk_theta"][nk_mask][:, 0],
        "d_tau": raw["nk_theta"][nk_mask][:, 1],
        "target_L": raw["lengths"][target_mask],
    }
    exact = {
        "kappa": (floor["nk_mean"][:, 0], floor["nk_covered"][:, 0]),
        "d_tau": (floor["nk_mean"][:, 1], floor["nk_covered"][:, 1]),
        "target_L": (floor["length_mean"], floor["length_covered"]),
    }
    middle = (OUTPUT_LOW + OUTPUT_HIGH) / 2

    def block(name: str, chosen: np.ndarray) -> dict:
        true = truth[name][chosen]
        means = np.stack([run[name][0].numpy()[chosen] for run in networks])
        covered = np.stack([run[name][1].numpy()[chosen] for run in networks])
        result = {
            "cells": int(chosen.sum()),
            "prior_mean_guess": rmse(middle[NAMES.index(name)] - true),
            "network": rmse(means - true),
            "network_per_seed": [rmse(mean - true) for mean in means],
            "network_coverage": float(covered.mean()),
            "floor": rmse(exact[name][0][chosen] - true),
            "floor_coverage": float(exact[name][1][chosen].mean()),
        }
        if name == "target_L":
            single = np.stack([run[name][0].numpy()[chosen] for run in networks_alone])
            result["network_one_nk_cell"] = rmse(single - true)
            result["floor_one_nk_cell"] = rmse(floor["length_mean_one_cell"][chosen] - true)
        return result

    name = "cell_graph" + (f"_noise{args.noise:g}" if args.noise > 0 else "")
    output = args.report or Path(f"data/{name}.json")
    report: dict = {
        "noise": args.noise,
        "samples": args.samples,
        "test_scenes": scenes,
        "train_seed": TRAIN_SEED,
        "test_seed": TEST_SEED,
        "seeds": len(folders),
        "candidates_effective_median": float(np.median(floor["effective_candidates"])),
        "candidates_effective_1_percent": float(np.quantile(floor["effective_candidates"], 0.01)),
        "all": {},
        "by_nk_count": {},
        "length_by_nk_and_target_count": {},
    }

    def add(entry: dict, key: str, name: str, chosen: np.ndarray) -> None:
        # A small test set may not contain every combination of counts.
        if chosen.any():
            entry[key] = block(name, chosen)

    for name in ("kappa", "d_tau"):
        add(report["all"], name, name, np.ones(len(nk_scene), dtype=bool))
    several = target_count[target_scene] >= 2
    add(report["all"], "target_L_one_target", "target_L", ~several)
    add(report["all"], "target_L_several_targets", "target_L", several)
    for count in ALL_NK_COUNTS:
        entry: dict = {}
        for name in ("kappa", "d_tau"):
            add(entry, name, name, nk_count[nk_scene] == count)
        in_scene = nk_count[target_scene] == count
        add(entry, "target_L_several_targets", "target_L", several & in_scene)
        if entry:
            report["by_nk_count"][str(count)] = entry
        for targets in ALL_TARGET_COUNTS:
            chosen = in_scene & (target_count[target_scene] == targets)
            key = f"{count} NK, {targets} targets"
            add(report["length_by_nk_and_target_count"], key, "target_L", chosen)
    steps = np.linalg.norm(np.diff(raw["tracks"][nk_mask], axis=1), axis=-1).max(axis=1)
    error = np.abs(steps / raw["nk_theta"][nk_mask][:, 2] - 1)
    report["speed_from_longest_step"] = {
        "median_relative_error": float(np.median(error)),
        "99_percent": float(np.quantile(error, 0.99)),
    }
    if args.noise > 0:
        # How the networks trained without noise do on noisy tracks: must they be retrained?
        runs = [
            predict(load_network(p.parent), data) for p in sorted(args.root.glob("seed*/model.pt"))
        ]
        if runs:
            report["trained_without_noise"] = {
                name: {
                    "rmse": rmse(np.stack([run[name][0].numpy() for run in runs]) - truth[name]),
                    "coverage": float(np.mean([run[name][1].numpy().mean() for run in runs])),
                    "floor": rmse(exact[name][0] - truth[name]),
                }
                for name in NAMES
            }
            print(f"trained without noise, on noisy tracks: {report['trained_without_noise']}")
    write_json(output, report)
    for title, entry in (*report["all"].items(), *report["by_nk_count"].items()):
        rows = entry.items() if title in report["by_nk_count"] else [(title, entry)]
        for name, values in rows:
            label = f"{title} NK: {name}" if title in report["by_nk_count"] else name
            shown = {k: round(v, 4) for k, v in values.items() if isinstance(v, (int, float))}
            print(f"{label:34s} {shown}")
    print(f"wrote {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("train", "evaluate"))
    parser.add_argument("--root", type=Path, default=Path("artifacts/cell_graph"))
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument(
        "--noise",
        type=float,
        default=0.01,
        help="position noise relative to the speed of the NK cell; 0 for noise-free tracks",
    )
    parser.add_argument("--samples", type=int, default=50)
    parser.add_argument("--scenes", type=int, default=40_000)
    parser.add_argument("--test-scenes", type=int, default=3000)
    parser.add_argument("--candidates", type=int, default=8192)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    train(args) if args.command == "train" else evaluate(args)


if __name__ == "__main__":
    main()
