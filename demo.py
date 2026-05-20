"""End-to-end demo of FGSM and adversarial training on MNIST.

Trains a naive MLP and an adversarially-trained MLP (or loads cached
checkpoints), then produces two figures:

1. ``fgsm_examples.png`` — a few MNIST images, their FGSM perturbations,
   and the resulting adversarial images with the naive model's predictions.
2. ``robustness_curve.png`` — clean and FGSM-attacked test accuracy of
   both models across a sweep of epsilon.

Run with::

    python demo.py                  # uses sensible defaults
    python demo.py --epochs 3       # train longer
    python demo.py --no-show        # save figures without opening windows
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from data import get_loaders
from fgsm import fgsm_attack
from model import MLP, build_model
from train import evaluate, train_model

MODELS_DIR = Path("models")
FIGURES_DIR = Path("figures")


def load_or_train(
    mode: str,
    epochs: int,
    epsilon: float,
    device: torch.device,
) -> MLP:
    """Load a cached model for ``mode`` if present, otherwise train and cache it."""
    path = MODELS_DIR / f"{mode}.pt"
    if path.exists():
        print(f"[{mode}] loading cached checkpoint from {path}")
        model = build_model(device)
        state = torch.load(path, map_location=device)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        model.load_state_dict(state)
        model.eval()
        return model

    print(f"[{mode}] no checkpoint at {path}, training {epochs} epoch(s)…")
    model = train_model(mode=mode, epochs=epochs, epsilon=epsilon, device=device)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)
    print(f"[{mode}] saved {path}")
    return model


def fgsm_sign(model: MLP, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Return ``sign(grad_x L)`` — the raw FGSM direction, useful for plots."""
    x = x.detach().clone().requires_grad_(True)
    loss = F.cross_entropy(model(x), y)
    (grad,) = torch.autograd.grad(loss, x)
    return grad.sign().detach()


def plot_fgsm_examples(
    model: MLP,
    images: torch.Tensor,
    labels: torch.Tensor,
    epsilon: float,
    out_path: Path,
) -> None:
    """Plot a (n_examples x 3) grid: clean, sign(grad), adversarial."""
    n = images.size(0)
    model.eval()

    with torch.no_grad():
        clean_pred = model(images).argmax(1)
    perturb = fgsm_sign(model, images, labels)
    x_adv = fgsm_attack(model, images, labels, epsilon=epsilon)
    with torch.no_grad():
        adv_pred = model(x_adv).argmax(1)

    fig, axes = plt.subplots(n, 3, figsize=(7.5, 2.5 * n))
    if n == 1:
        axes = axes[None, :]

    for row in range(n):
        true_label = int(labels[row].item())
        cp = int(clean_pred[row].item())
        ap = int(adv_pred[row].item())

        axes[row, 0].imshow(images[row, 0].cpu().numpy(), cmap="gray", vmin=0, vmax=1)
        axes[row, 0].set_title(f"clean — true {true_label} / pred {cp}")

        axes[row, 1].imshow(perturb[row, 0].cpu().numpy(), cmap="gray", vmin=-1, vmax=1)
        axes[row, 1].set_title(r"sign$(\nabla_x L)$")

        color = "tab:green" if ap == true_label else "tab:red"
        axes[row, 2].imshow(x_adv[row, 0].cpu().numpy(), cmap="gray", vmin=0, vmax=1)
        axes[row, 2].set_title(
            rf"adv ($\varepsilon$={epsilon}) — pred {ap}",
            color=color,
        )

        for col in range(3):
            axes[row, col].axis("off")

    fig.suptitle("FGSM attack on the naive MLP", fontsize=13)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    print(f"wrote {out_path}")


def plot_robustness_curve(
    naive_model: MLP,
    adv_model: MLP,
    test_loader,
    epsilons: list[float],
    train_epsilon: float,
    device: torch.device,
    out_path: Path,
) -> None:
    """Sweep epsilon and plot test accuracy of both models."""
    print("evaluating naive model across epsilon…")
    naive_acc = [evaluate(naive_model, test_loader, epsilon=e, device=device) for e in epsilons]
    print("evaluating adversarial model across epsilon…")
    adv_acc = [evaluate(adv_model, test_loader, epsilon=e, device=device) for e in epsilons]

    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(epsilons, [a * 100 for a in naive_acc], marker="o", label="naive MLP")
    ax.plot(epsilons, [a * 100 for a in adv_acc], marker="s", label="adversarially trained MLP")
    ax.axvline(train_epsilon, color="grey", ls="--", alpha=0.6, label=f"train $\\varepsilon$ = {train_epsilon}")
    ax.set_xlabel(r"attack $\varepsilon$ (FGSM $L_\infty$ budget)")
    ax.set_ylabel("test accuracy (%)")
    ax.set_ylim(0, 100)
    ax.set_title("Robustness vs attack strength")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    print(f"wrote {out_path}")

    print("\n  eps  | naive | adversarial")
    print("  -----+-------+------------")
    for e, n, a in zip(epsilons, naive_acc, adv_acc):
        print(f"  {e:>4.2f} | {n*100:5.2f} | {a*100:5.2f}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--epochs", type=int, default=2, help="epochs per model when training")
    p.add_argument("--epsilon", type=float, default=0.25, help="FGSM budget used for adversarial training")
    p.add_argument("--n-examples", type=int, default=4, help="MNIST images to show in the attack figure")
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-show", action="store_true", help="save figures without opening windows")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device(args.device)

    naive_model = load_or_train("naive", args.epochs, args.epsilon, device)
    adv_model = load_or_train("adversarial", args.epochs, args.epsilon, device)

    _, test_loader = get_loaders(batch_size=256)

    test_dataset = test_loader.dataset
    rng = np.random.default_rng(args.seed)
    idx = rng.choice(len(test_dataset), size=args.n_examples, replace=False)
    images = torch.stack([test_dataset[i][0] for i in idx]).to(device)
    labels = torch.tensor([test_dataset[i][1] for i in idx], dtype=torch.long, device=device)

    plot_fgsm_examples(
        naive_model, images, labels, epsilon=args.epsilon,
        out_path=FIGURES_DIR / "fgsm_examples.png",
    )

    epsilons = [round(e, 3) for e in np.linspace(0.0, 0.35, 8).tolist()]
    plot_robustness_curve(
        naive_model, adv_model, test_loader, epsilons,
        train_epsilon=args.epsilon, device=device,
        out_path=FIGURES_DIR / "robustness_curve.png",
    )

    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
