"""Training loops for naive and adversarial MNIST classifiers.

Also provides a thin CLI::

    python train.py --mode naive       --epochs 3 --out models/naive.pt
    python train.py --mode adversarial --epochs 3 --out models/adversarial.pt
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Iterable

import torch
from torch import nn

from data import get_loaders
from fgsm import fgsm_attack
from model import MLP, build_model


def train_model(
    mode: str = "naive",
    epochs: int = 3,
    batch_size: int = 128,
    lr: float = 1e-3,
    epsilon: float = 0.25,
    device: str | torch.device = "cpu",
    seed: int = 0,
) -> MLP:
    """Train an MLP on MNIST and return it.

    ``mode="naive"`` does plain cross-entropy on clean data.
    ``mode="adversarial"`` builds each batch from 50% clean + 50% FGSM(epsilon)
    examples, with the perturbations generated on the fly using the model's
    current weights.
    """
    if mode not in {"naive", "adversarial"}:
        raise ValueError(f"unknown mode {mode!r}; expected 'naive' or 'adversarial'")

    torch.manual_seed(seed)
    device = torch.device(device)

    train_loader, test_loader = get_loaders(batch_size=batch_size)
    model = build_model(device)
    optim = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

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
                half = x.size(0) // 2
                x_adv = fgsm_attack(model, x[half:], y[half:], epsilon=epsilon)
                x_batch = torch.cat([x[:half], x_adv], dim=0)
                y_batch = torch.cat([y[:half], y[half:]], dim=0)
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
        adv_acc = evaluate(model, test_loader, epsilon=epsilon, device=device)

        print(
            f"[{mode}] epoch {epoch}/{epochs}: "
            f"loss={train_loss:.4f}  "
            f"train_acc={train_acc*100:5.2f}%  "
            f"test_clean={clean_acc*100:5.2f}%  "
            f"test_adv(eps={epsilon})={adv_acc*100:5.2f}%  "
            f"({time.time() - start:.1f}s)"
        )

    return model


@torch.no_grad()
def _accuracy_clean(model: nn.Module, loader: Iterable, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0
    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        correct += (model(x).argmax(1) == y).sum().item()
        total += y.size(0)
    return correct / max(total, 1)


def _accuracy_adv(model: nn.Module, loader: Iterable, epsilon: float, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0
    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        x_adv = fgsm_attack(model, x, y, epsilon=epsilon)
        with torch.no_grad():
            correct += (model(x_adv).argmax(1) == y).sum().item()
        total += y.size(0)
    return correct / max(total, 1)


def evaluate(
    model: nn.Module,
    loader: Iterable,
    epsilon: float = 0.0,
    device: str | torch.device = "cpu",
) -> float:
    """Accuracy on ``loader``; uses FGSM at the given ``epsilon`` if non-zero."""
    device = torch.device(device)
    if epsilon == 0.0:
        return _accuracy_clean(model, loader, device)
    return _accuracy_adv(model, loader, epsilon, device)


def _cli() -> None:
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
    args = p.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    model = train_model(
        mode=args.mode,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        epsilon=args.epsilon,
        device=args.device,
        seed=args.seed,
    )
    torch.save(model.state_dict(), args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    _cli()
