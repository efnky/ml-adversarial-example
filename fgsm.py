"""Fast Gradient Sign Method (Goodfellow et al., 2015)."""

from __future__ import annotations

import torch
from torch import nn


def fgsm_attack(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    epsilon: float,
    loss_fn: nn.Module | None = None,
    clamp: tuple[float, float] = (0.0, 1.0),
) -> torch.Tensor:
    """Generate an FGSM adversarial example.

    Implements ``x_adv = clip(x + epsilon * sign(grad_x L(theta, x, y)))``.

    Parameters
    ----------
    model:
        The classifier providing the gradient. Its parameters are NOT updated.
    x:
        Input batch in ``[0, 1]``, shape ``(N, 1, 28, 28)`` for MNIST.
    y:
        Ground-truth labels, shape ``(N,)``.
    epsilon:
        L_inf perturbation budget. ``epsilon == 0`` returns ``x`` unchanged.
    loss_fn:
        Loss used to compute the gradient. Defaults to cross-entropy.
    clamp:
        Pixel range to project back into after the perturbation.
    """
    if epsilon == 0:
        return x.detach().clone()

    if loss_fn is None:
        loss_fn = nn.CrossEntropyLoss()

    was_training = model.training
    model.eval()

    x_adv = x.detach().clone().requires_grad_(True)
    logits = model(x_adv)
    loss = loss_fn(logits, y)

    grad = torch.autograd.grad(loss, x_adv, retain_graph=False, create_graph=False)[0]
    x_adv = x_adv.detach() + epsilon * grad.sign()
    x_adv = x_adv.clamp(*clamp)

    if was_training:
        model.train()
    return x_adv


def fgsm_perturbation(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    loss_fn: nn.Module | None = None,
) -> torch.Tensor:
    """Return the unit-magnitude FGSM direction ``sign(grad_x L)``.

    Useful for the visualization tab where we want to show the perturbation
    independently of ``epsilon``.
    """
    if loss_fn is None:
        loss_fn = nn.CrossEntropyLoss()

    was_training = model.training
    model.eval()

    x_adv = x.detach().clone().requires_grad_(True)
    logits = model(x_adv)
    loss = loss_fn(logits, y)
    grad = torch.autograd.grad(loss, x_adv)[0]

    if was_training:
        model.train()
    return grad.sign().detach()
