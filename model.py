"""Small MLP used both for the FGSM demo and for the adversarial training tab."""

from __future__ import annotations

import torch
from torch import nn


class MLP(nn.Module):
    """784 -> 256 -> 256 -> 10 multilayer perceptron.

    Matches the spirit of the MNIST MLP used in Goodfellow et al. (2015):
    small enough to train quickly on CPU, large enough to clearly show
    the FGSM phenomenon and the benefit of adversarial training.
    """

    def __init__(self, hidden: int = 256, num_classes: int = 10) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_model(device: str | torch.device = "cpu") -> MLP:
    model = MLP()
    model.to(device)
    return model
