"""Train and compare a graph-embedding posterior with the summary-statistic posterior.

Both models see the same simulated walks (the simulator seeds each walk by its index, so the raw and
summary encodings describe identical trajectories), the same density estimator, train/validation
split, optimiser and step-size schedule, and are scored on the same test scenes. A third column
gives the exact posterior of the turns (``information_limits.py``), which no network can beat on
average for kappa and d_tau.

In noise-free walks the speed can be read off almost exactly, and its precision dominates the
training loss. ``--variant without_speed`` infers only kappa, d_tau and target_L, from the same
walks.

Walks are recorded with position noise (``--noise``, relative to the speed of the walker, 1% by
default; 0 gives noise-free walks). Noise-free walks let a network read the decay length from
speed differences of 1e-5, see ``speed_artifact.py``. Networks, data and reports of different noise
levels are kept apart.

Training writes a checkpoint after every epoch and resumes from it, so it can be interrupted at any
time. ``run_gnn_comparison.sh`` runs everything; the steps can also be run one at a time:

    python train_gnn_comparison.py train --model summary --seed 1
    python train_gnn_comparison.py train --model gnn --seed 1
    python train_gnn_comparison.py evaluate
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sbi.neural_nets import posterior_nn
from sbi.utils import BoxUniform

from gnn_model import SceneGraphNet
from information_limits import exact_posteriors
from multitarget_model import MAX_TARGETS, SEQUENCE_LENGTH, simulate_dataset
from posterior_scoring import rmse, score_posterior
from restartNetwork import load_posterior_flattened
from resumable import cached, configure_torch, fit, split, write_json
from train_multitarget_model import HIGH, LOW, make_dataset

NAMES = ("kappa", "d_tau", "target_L", "s")
VARIANTS = {"with_speed": 4, "without_speed": 3}
FEATURES = {"gnn": "raw", "summary": "summary"}
SIM = {"radius": 80.0, "target_L_mode": "physical_length", "turn_bias_mode": "wrapped"}
TRAIN_SEED = 123
TEST_SEED = 3_000_999
DRAWS = 1000
PRIOR_SD = (HIGH - LOW) / np.sqrt(12.0)
OLD_CHECKPOINT = Path("NN/multitarget_summary/posterior_flat_multi_target_cancer.pt")


def training_data(args, features: str):
    def make():
        theta, x, counts = make_dataset(
            args.n_sim,
            seed=TRAIN_SEED,
            workers=args.workers,
            feature_mode=features,
            position_noise=args.noise,
            **SIM,
        )
        return {"theta": theta, "x": x, "counts": counts}

    return cached(base_of(args) / "cache" / f"train_{features}_{args.n_sim}.npz", make)


def test_block(args, count: int, features: str):
    seed = TEST_SEED + count
    theta = np.random.default_rng(seed).uniform(LOW, HIGH, (args.scenes, 4)).astype(np.float32)
    x = simulate_dataset(
        theta,
        np.full(args.scenes, count),
        seed=seed,
        workers=args.workers,
        feature_mode=features,
        position_noise=args.noise,
        **SIM,
    )
    return theta, x


def test_data(args, features: str):
    def make():
        blocks = [test_block(args, c, features) for c in range(1, MAX_TARGETS + 1)]
        return {
            "theta": np.concatenate([block[0] for block in blocks]),
            "x": np.concatenate([block[1] for block in blocks]),
            "counts": np.repeat(np.arange(1, MAX_TARGETS + 1), args.scenes),
        }

    return cached(base_of(args) / "cache" / f"test_{features}_{args.scenes}.npz", make)


def reference_data(args, raw: dict[str, np.ndarray]):
    """Exact posteriors of the test scenes. The walks under the noise are the same for any level."""

    def make():
        blocks = []
        for count in range(1, MAX_TARGETS + 1):
            mask = raw["counts"] == count
            blocks.append(
                exact_posteriors(raw["theta"][mask], count, TEST_SEED + count, workers=args.workers)
            )
        return {key: np.concatenate([block[key] for block in blocks]) for key in blocks[0]}

    return cached(args.root / "cache" / f"reference_{args.scenes}.npz", make)


def make_flow(model: str, density: str, theta: torch.Tensor, x: torch.Tensor):
    if model == "gnn":
        # z_score_x must stay "none": the module needs raw coordinates and 0/1 presence flags.
        builder = posterior_nn(model=density, embedding_net=SceneGraphNet(), z_score_x="none")
        return builder(theta[:2000], x[:2000])
    return posterior_nn(model=density, z_score_x="independent")(theta[:20000], x[:20000])


def reflect(x: torch.Tensor, flip: torch.Tensor) -> torch.Tensor:
    """Mirror the scenes selected by ``flip``. The simulator has no preferred handedness."""
    sign = torch.ones_like(x)
    nk = SEQUENCE_LENGTH * 3
    rows = torch.where(flip)[0]
    columns = torch.cat((torch.arange(1, nk, 3), torch.arange(nk + 1, x.shape[1], 3)))
    sign[rows[:, None], columns.to(x.device)[None, :]] = -1.0
    return x * sign


def parameters_of(args) -> int:
    """Number of leading parameters that are inferred: the variant without speed leaves out s."""
    return VARIANTS[args.variant]


def base_of(args) -> Path:
    """Folder of one noise level: the noise-free runs stay where they have always been."""
    return args.root if args.noise == 0 else args.root / f"noise_{args.noise:g}"


def root_of(args) -> Path:
    base = base_of(args)
    return base if args.variant == "with_speed" else base / args.variant


def mean_loss(flow, theta, x, batch_size: int) -> float:
    total = 0.0
    for start in range(0, len(theta), batch_size):
        part = slice(start, start + batch_size)
        total += flow.loss(theta[part], condition=x[part]).sum().item()
    return total / len(theta)


def train(args) -> None:
    folder = root_of(args) / f"{args.model}_seed{args.seed}"
    if (folder / "result.json").exists():
        print(f"{folder.name}: already finished", flush=True)
        return
    configure_torch(args.threads)
    settings = {
        "model": args.model,
        "variant": args.variant,
        "density": args.density,
        "seed": args.seed,
        "n_simulations": args.n_sim,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "epochs": args.epochs,
        "noise": args.noise,
    }
    data = training_data(args, FEATURES[args.model])
    fit_part, val_part = split(args.n_sim, args.seed)
    theta = torch.from_numpy(data["theta"][:, : parameters_of(args)])
    x = torch.from_numpy(data["x"])
    torch.manual_seed(args.seed)
    flow = make_flow(args.model, args.density, theta[fit_part], x[fit_part]).to(args.device)
    val_theta, val_x = theta[val_part].to(args.device), x[val_part].to(args.device)
    theta, x = theta.to(args.device), x.to(args.device)

    def loss(index, generator):
        index = index.to(args.device)
        batch = x[index]
        if args.model == "gnn":
            flip = torch.rand(len(index), generator=generator).to(args.device) < 0.5
            batch = reflect(batch, flip)
        return flow.loss(theta[index], condition=batch).mean()

    fit(
        flow,
        folder,
        settings,
        indices=fit_part,
        loss=loss,
        validation_loss=lambda: mean_loss(flow, val_theta, val_x, 2000),
    )


def load_flow(folder: Path, input_length: int, parameters: int, device: str):
    checkpoint = torch.load(folder / "model.pt", map_location="cpu", weights_only=True)
    torch.manual_seed(0)
    # The builder only needs example shapes; every learned value comes from the checkpoint.
    theta = BoxUniform(torch.tensor(LOW), torch.tensor(HIGH)).sample((8,))[:, :parameters]
    x = torch.rand(8, input_length)
    x[:, -MAX_TARGETS * 3 :] = 1.0
    flow = make_flow(checkpoint["model"], checkpoint["density"], theta, x)
    flow.load_state_dict(checkpoint["state_dict"], strict=True)
    return flow.to(device).eval()


def paired_ratio(a: np.ndarray, b: np.ndarray, rng, repeats: int = 2000) -> list[float]:
    """RMSE(a) / RMSE(b) with a 95% interval from resampling scenes. Arrays are (seed, scene)."""
    square_a, square_b = np.mean(a**2, axis=0), np.mean(b**2, axis=0)
    index = rng.integers(0, len(square_a), (repeats, len(square_a)))
    ratios = np.sqrt(square_a[index].mean(1) / square_b[index].mean(1))
    return [
        float(np.sqrt(square_a.mean() / square_b.mean())),
        *(float(value) for value in np.quantile(ratios, [0.025, 0.975])),
    ]


def evaluate(args) -> None:
    configure_torch(args.threads)
    size = parameters_of(args)
    names, low, high = NAMES[:size], LOW[:size], HIGH[:size]
    raw, summary = (test_data(args, features) for features in ("raw", "summary"))
    theta, counts = raw["theta"][:, :size], raw["counts"]
    if not np.array_equal(raw["theta"], summary["theta"]):
        raise RuntimeError("raw and summary test scenes are not paired")
    inputs = {"raw": raw["x"], "summary": summary["x"]}
    reference = reference_data(args, raw)

    def score(flow, x):
        return score_posterior(
            flow, theta, x, low, high, draws=DRAWS, seed=TEST_SEED, device=args.device
        )

    models: dict[str, dict[int, dict[str, np.ndarray]]] = {}
    training = {}
    for model, features in FEATURES.items():
        for folder in sorted(root_of(args).glob(f"{model}_seed*")):
            if not (folder / "model.pt").exists():
                continue
            flow = load_flow(folder, inputs[features].shape[1], size, args.device)
            seed = int(folder.name.rsplit("seed", 1)[1])
            models.setdefault(model, {})[seed] = score(flow, inputs[features])
            result = json.loads((folder / "result.json").read_text())
            training[folder.name] = {k: v for k, v in result.items() if k != "history"}
    seeds = sorted(set(models.get("gnn", {})) & set(models.get("summary", {})))
    if not seeds:
        raise RuntimeError("no seed has both a trained GNN and a trained summary model")
    columns = {model: [models[model][seed] for seed in seeds] for model in ("gnn", "summary")}
    if OLD_CHECKPOINT.exists() and args.variant == "with_speed":
        prior = BoxUniform(torch.tensor(LOW), torch.tensor(HIGH))
        old = load_posterior_flattened(OLD_CHECKPOINT, prior).potential_fn.posterior_estimator
        columns["existing_checkpoint"] = [score(old.to(args.device).eval(), inputs["summary"])]
    if args.noise > 0 and args.variant == "with_speed":
        # How the networks trained without noise do on noisy walks: must they be retrained?
        for model, features in FEATURES.items():
            folders = [
                f for f in sorted(args.root.glob(f"{model}_seed*")) if (f / "model.pt").exists()
            ]
            if folders:
                flows = [
                    load_flow(f, inputs[features].shape[1], size, args.device) for f in folders
                ]
                columns[f"{model}_without_noise"] = [
                    score(flow, inputs[features]) for flow in flows
                ]

    rng = np.random.default_rng(0)
    groups = {"single (1)": counts == 1, "multi (2-5)": counts >= 2, "all": counts > 0}
    groups.update({str(c): counts == c for c in range(2, MAX_TARGETS + 1)})
    name = "gnn_comparison" + (f"_noise{args.noise:g}" if args.noise > 0 else "")
    name += "" if args.variant == "with_speed" else f"_{args.variant}"
    output = args.report or Path(f"data/{name}.json")
    report = {
        "variant": args.variant,
        "noise": args.noise,
        "scenes_per_count": args.scenes,
        "draws": DRAWS,
        "test_seed": TEST_SEED,
        "model_seeds": seeds,
        "training": training,
        "groups": {},
    }
    for group, mask in groups.items():
        block: dict = {"scenes": int(mask.sum())}
        block["prior_mean_guess"] = {
            "rmse": dict(zip(names, rmse((low + high) / 2 - theta[mask]).tolist(), strict=True))
        }
        for model, runs in columns.items():
            error = np.stack([run["error"][mask] for run in runs])
            cover = np.stack([run["covered"][mask] for run in runs])
            per_seed = np.stack([rmse(run["error"][mask]) for run in runs])
            block[model] = {
                "rmse": dict(zip(names, rmse(error).tolist(), strict=True)),
                "rmse_per_seed": dict(zip(names, per_seed.T.tolist(), strict=True)),
                "coverage": dict(zip(names, cover.mean((0, 1)).tolist(), strict=True)),
                "mean_log_prob": float(np.mean([run["log_prob"][mask].mean() for run in runs])),
                "accepted": float(np.mean([run["accepted"][mask].mean() for run in runs])),
                "failed_scenes": int(sum((run["accepted"][mask] == 0).sum() for run in runs)),
            }
        for key, some in (("", NAMES[:3]), ("_known_L", NAMES[:2])):
            error = reference[f"mean{key}"][mask] - theta[mask][:, : len(some)]
            block[f"exact_path{key}"] = {
                "rmse": dict(zip(some, rmse(error).tolist(), strict=True)),
                "coverage": dict(
                    zip(some, reference[f"covered{key}"][mask].mean(0).tolist(), strict=True)
                ),
            }
        gnn, base = (
            np.stack([run["error"][mask] for run in columns[model]]) for model in ("gnn", "summary")
        )
        block["gnn_over_summary_rmse"] = {
            name: paired_ratio(gnn[..., j], base[..., j], rng) for j, name in enumerate(names)
        }
        difference = np.mean(
            [
                g["log_prob"][mask] - s["log_prob"][mask]
                for g, s in zip(columns["gnn"], columns["summary"], strict=True)
            ],
            axis=0,
        )
        block["gnn_minus_summary_log_prob"] = [
            float(difference.mean()),
            float(difference.std(ddof=1) / np.sqrt(len(difference))),
        ]
        report["groups"][group] = block
    write_json(output, report)

    def line(label: str, entry: dict) -> str:
        parts = [f"{name}={entry['rmse'][name]:.4g}" for name in NAMES if name in entry["rmse"]]
        text = f"{label:>20}  RMSE " + " ".join(parts)
        if "coverage" in entry:
            text += "  cover " + "/".join(f"{value:.2f}" for value in entry["coverage"].values())
        return text

    for group, block in report["groups"].items():
        print(f"\n=== targets: {group}, {block['scenes']} scenes, model seeds {seeds} ===")
        for model in ("prior_mean_guess", *columns, "exact_path", "exact_path_known_L"):
            print(line(model, block[model]))
        print(
            "    GNN/summary RMSE  "
            + " ".join(
                f"{name}={value[0]:.3f} [{value[1]:.3f}, {value[2]:.3f}]"
                for name, value in block["gnn_over_summary_rmse"].items()
            )
        )
        print("    GNN log-prob gain {:.3f} +- {:.3f}".format(*block["gnn_minus_summary_log_prob"]))
    print(f"\nwrote {output}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("train", "evaluate"))
    parser.add_argument("--model", choices=tuple(FEATURES), default="gnn")
    parser.add_argument("--root", type=Path, default=Path("artifacts/gnn_comparison"))
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument(
        "--variant",
        choices=tuple(VARIANTS),
        default="with_speed",
        help="without_speed leaves s out of the inferred parameters (same walks, same scenes)",
    )
    parser.add_argument(
        "--noise",
        type=float,
        default=0.01,
        help="position noise relative to the speed of the walker; 0 for noise-free walks",
    )
    parser.add_argument("--scenes", type=int, default=1000, help="test scenes per target count")
    parser.add_argument("--density", choices=("nsf", "maf"), default="nsf")
    parser.add_argument("--n-sim", type=int, default=200_000)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--threads", type=int, default=8)
    # CPU by default: on this laptop a suspend corrupts the CUDA context and kills the run.
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    train(args) if args.command == "train" else evaluate(args)


if __name__ == "__main__":
    main()
