"""Training that can be interrupted at any time, and small file helpers."""

from __future__ import annotations

import json
import math
import os
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path

import numpy as np
import torch


def configure_torch(threads: int) -> None:
    torch.set_num_threads(threads)
    # Distance features decay into denormal numbers, which are very slow on a CPU.
    torch.set_flush_denormal(True)


def save_atomically(path: Path, write) -> None:
    """Write to a temporary file first, so an interruption never leaves a broken file behind."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{os.getpid()}.{path.name}")
    write(temporary)
    os.replace(temporary, path)


def write_json(path: Path, content: dict) -> None:
    save_atomically(path, lambda p: p.write_text(json.dumps(content, indent=2) + "\n"))


def cached(path: Path, make) -> dict[str, np.ndarray]:
    if path.exists():
        with np.load(path) as data:
            return {key: data[key] for key in data.files}
    start = time.monotonic()
    data = make()

    def write(target: Path) -> None:
        with target.open("wb") as handle:
            np.savez(handle, **data)

    save_atomically(path, write)
    print(f"computed {path.name} in {time.monotonic() - start:.0f}s", flush=True)
    return data


def schedule(update: int, total: int, warmup: int = 500) -> float:
    """Step-size factor: linear warm-up, then cosine decay over a fixed number of updates."""
    ramp = min(1.0, (update + 1) / min(warmup, max(total // 4, 1)))
    return ramp * 0.5 * (1.0 + math.cos(math.pi * update / total))


def split(size: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Random 90% of the indices for fitting and 10% for validation."""
    order = torch.from_numpy(np.random.default_rng(seed).permutation(size))
    return order[size // 10 :], order[: size // 10]


def fit(
    model: torch.nn.Module,
    folder: Path,
    settings: dict,
    *,
    indices: torch.Tensor,
    loss: Callable[[torch.Tensor, torch.Generator], torch.Tensor],
    validation_loss: Callable[[], float],
) -> None:
    """Minimise ``loss(batch indices, random generator)`` and keep the best weights.

    ``settings`` needs seed, epochs, batch_size and learning_rate. The state is saved after every
    epoch, and a later call with the same settings continues from it exactly. Writes ``model.pt``
    and ``result.json`` when done.
    """
    device = next(model.parameters()).device
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"])
    batches = -(-len(indices) // settings["batch_size"])
    history: list[dict[str, float]] = []
    best = {"loss": float("inf"), "epoch": 0, "state": None}
    state_path = folder / "state.pt"
    if state_path.exists():
        state = torch.load(state_path, map_location=device, weights_only=False)
        if state["settings"] != settings:
            raise RuntimeError(f"{state_path} was made with different settings; move it away first")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        history, best = state["history"], state["best"]
        print(f"{folder.name}: resuming after epoch {len(history)}", flush=True)

    while len(history) < settings["epochs"]:
        epoch = len(history) + 1
        start = time.monotonic()
        # Seeded by epoch, so an interrupted run continues with the order it would have used.
        generator = torch.Generator().manual_seed(settings["seed"] * 1_000_003 + epoch)
        shuffled = indices[torch.randperm(len(indices), generator=generator)]
        model.train()
        total = 0.0
        for number, batch in enumerate(shuffled.split(settings["batch_size"])):
            rate = settings["learning_rate"] * schedule(
                (epoch - 1) * batches + number, settings["epochs"] * batches
            )
            for group in optimizer.param_groups:
                group["lr"] = rate
            value = loss(batch, generator)
            if not torch.isfinite(value):
                raise RuntimeError(f"non-finite training loss in epoch {epoch}")
            optimizer.zero_grad()
            value.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total += value.item() * len(batch)
        model.eval()
        with torch.no_grad():
            current = validation_loss()
        history.append(
            {
                "train": total / len(indices),
                "validation": current,
                "learning_rate": rate,
                "seconds": time.monotonic() - start,
            }
        )
        if current < best["loss"]:
            weights = {key: value.detach().clone() for key, value in model.state_dict().items()}
            best = {"loss": current, "epoch": epoch, "state": weights}
        state = {
            "settings": settings,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "history": history,
            "best": best,
        }
        save_atomically(state_path, partial(torch.save, state))
        print(
            f"{folder.name} epoch {epoch}: train {history[-1]['train']:.4f} "
            f"validation {current:.4f} (best {best['loss']:.4f} at {best['epoch']}) "
            f"lr {rate:.1e} {history[-1]['seconds']:.0f}s",
            flush=True,
        )

    weights = {key: value.cpu() for key, value in best["state"].items()}
    save_atomically(
        folder / "model.pt", lambda path: torch.save({"state_dict": weights, **settings}, path)
    )
    result = {
        **settings,
        "parameters": sum(p.numel() for p in model.parameters()),
        "best_epoch": best["epoch"],
        "best_validation_loss": best["loss"],
        "train_seconds": sum(entry["seconds"] for entry in history),
        "history": history,
    }
    write_json(folder / "result.json", result)
    print(f"{folder.name}: finished, best validation loss {best['loss']:.4f}", flush=True)
