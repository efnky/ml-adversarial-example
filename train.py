"""Training loops for naive and adversarial MNIST classifiers.

Exposes both a CLI (``python train.py --mode adversarial ...``) and a small
library API (``train_model``) used by the Streamlit app so that we can stream
per-epoch progress back to the UI.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

import torch
from torch import nn

from data import get_loaders
from fgsm import fgsm_attack
from model import MLP, build_model


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


@dataclass
class EpochStats:
    epoch: int
    train_loss: float
    train_acc: float
    test_acc_clean: float
    test_acc_adv: float
    seconds: float


@dataclass
class TrainResult:
    model: MLP
    history: list[EpochStats] = field(default_factory=list)


ProgressFn = Callable[[EpochStats], None]


def train_model(
    mode: str = "naive",
    epochs: int = 3,
    batch_size: int = 128,
    lr: float = 1e-3,
    epsilon: float = 0.25,
    eval_epsilon: float | None = None,
    device: str | torch.device = "cpu",
    seed: int = 0,
    progress: ProgressFn | None = None,
) -> TrainResult:
    """Train an MLP on MNIST.

    Parameters
    ----------
    mode:
        ``"naive"`` -> standard cross-entropy on clean data.
        ``"adversarial"`` -> each batch is 50% clean + 50% FGSM(epsilon) examples,
        generated on-the-fly with the model's current weights.
    epsilon:
        FGSM L_inf budget used during adversarial training.
    eval_epsilon:
        Epsilon used for the per-epoch robustness eval. Defaults to ``epsilon``
        if adversarial training, ``0.25`` otherwise.
    progress:
        Optional callback receiving an :class:`EpochStats` after every epoch.
        Used by the Streamlit app to redraw a live progress chart.
    """
    if mode not in {"naive", "adversarial"}:
        raise ValueError(f"unknown mode {mode!r}; expected 'naive' or 'adversarial'")

    torch.manual_seed(seed)
    device = torch.device(device)
    eval_epsilon = eval_epsilon if eval_epsilon is not None else (epsilon if mode == "adversarial" else 0.25)

    train_loader, test_loader = get_loaders(batch_size=batch_size)
    model = build_model(device)
    optim = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    result = TrainResult(model=model)

    for epoch in range(1, epochs + 1):
        start = time.time()
        model.train()
        running_loss = 0.0
        n_correct = 0
        n_seen = 0

        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)

            if mode == "adversarial":
                # 50% clean / 50% FGSM with on-the-fly perturbations.
                half = x.size(0) // 2
                x_clean = x[:half]
                y_clean = y[:half]
                x_to_attack = x[half:]
                y_to_attack = y[half:]
                x_adv = fgsm_attack(model, x_to_attack, y_to_attack, epsilon=epsilon)
                x_batch = torch.cat([x_clean, x_adv], dim=0)
                y_batch = torch.cat([y_clean, y_to_attack], dim=0)
            else:
                x_batch, y_batch = x, y

            optim.zero_grad()
            logits = model(x_batch)
            loss = loss_fn(logits, y_batch)
            loss.backward()
            optim.step()

            running_loss += loss.item() * x_batch.size(0)
            n_correct += (logits.argmax(1) == y_batch).sum().item()
            n_seen += x_batch.size(0)

        train_loss = running_loss / max(n_seen, 1)
        train_acc = n_correct / max(n_seen, 1)

        clean_acc = evaluate(model, test_loader, epsilon=0.0, device=device)
        adv_acc = evaluate(model, test_loader, epsilon=eval_epsilon, device=device)

        stats = EpochStats(
            epoch=epoch,
            train_loss=train_loss,
            train_acc=train_acc,
            test_acc_clean=clean_acc,
            test_acc_adv=adv_acc,
            seconds=time.time() - start,
        )
        result.history.append(stats)
        if progress is not None:
            progress(stats)

    return result


@torch.no_grad()
def _accuracy_clean(model: nn.Module, loader: Iterable, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0
    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        pred = model(x).argmax(1)
        correct += (pred == y).sum().item()
        total += y.size(0)
    return correct / max(total, 1)


def _accuracy_adv(
    model: nn.Module, loader: Iterable, epsilon: float, device: torch.device
) -> float:
    model.eval()
    correct = 0
    total = 0
    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        x_adv = fgsm_attack(model, x, y, epsilon=epsilon)
        with torch.no_grad():
            pred = model(x_adv).argmax(1)
        correct += (pred == y).sum().item()
        total += y.size(0)
    return correct / max(total, 1)


def evaluate(
    model: nn.Module,
    loader: Iterable,
    epsilon: float = 0.0,
    device: str | torch.device = "cpu",
) -> float:
    """Accuracy on ``loader``; if ``epsilon > 0`` evaluates on FGSM examples."""
    device = torch.device(device)
    if epsilon == 0.0:
        return _accuracy_clean(model, loader, device)
    return _accuracy_adv(model, loader, epsilon, device)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train an MLP on MNIST (naive or adversarial).")
    p.add_argument("--mode", choices=("naive", "adversarial"), default="naive")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--epsilon", type=float, default=0.25,
                   help="FGSM L_inf budget used during adversarial training.")
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("models/model.pt"))
    return p.parse_args()


def _cli() -> None:
    args = _parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    def _log(stats: EpochStats) -> None:
        print(
            f"[{args.mode}] epoch {stats.epoch}: "
            f"loss={stats.train_loss:.4f} "
            f"train_acc={stats.train_acc*100:5.2f}% "
            f"test_clean={stats.test_acc_clean*100:5.2f}% "
            f"test_adv(eps)={stats.test_acc_adv*100:5.2f}% "
            f"({stats.seconds:.1f}s)"
        )

    result = train_model(
        mode=args.mode,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        epsilon=args.epsilon,
        device=args.device,
        seed=args.seed,
        progress=_log,
    )

    torch.save(
        {
            "state_dict": result.model.state_dict(),
            "mode": args.mode,
            "epsilon": args.epsilon,
            "epochs": args.epochs,
        },
        args.out,
    )
    print(f"saved {args.out}")


if __name__ == "__main__":
    _cli()
