"""MNIST data loading utilities shared by the trainer and the Streamlit app."""

from __future__ import annotations

import os
import ssl
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

DATA_ROOT = Path(os.environ.get("MNIST_ROOT", "data"))


def _ensure_ssl_certificates() -> None:
    """Point Python's default SSL context at certifi's CA bundle.

    Fresh Python installs on macOS (especially the python.org 3.14 build)
    ship without root certificates, which makes the torchvision MNIST
    download fail with ``CERTIFICATE_VERIFY_FAILED``. ``certifi`` is already
    pulled in transitively by requests/streamlit, so reuse its bundle.
    """
    try:
        import certifi  # type: ignore
    except ImportError:
        return
    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
    os.environ.setdefault("REQUESTS_CA_BUNDLE", certifi.where())
    ssl._create_default_https_context = lambda: ssl.create_default_context(cafile=certifi.where())


_ensure_ssl_certificates()


def _transform() -> transforms.Compose:
    """Convert to a tensor in [0, 1]. Stays in that range so FGSM clipping is valid."""
    return transforms.Compose([transforms.ToTensor()])


def get_mnist_datasets(root: Path | None = None) -> tuple[datasets.MNIST, datasets.MNIST]:
    root = root or DATA_ROOT
    root.mkdir(parents=True, exist_ok=True)
    train = datasets.MNIST(str(root), train=True, download=True, transform=_transform())
    test = datasets.MNIST(str(root), train=False, download=True, transform=_transform())
    return train, test


def get_loaders(
    batch_size: int = 128,
    num_workers: int = 0,
    root: Path | None = None,
) -> tuple[DataLoader, DataLoader]:
    train, test = get_mnist_datasets(root=root)
    train_loader = DataLoader(
        train, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )
    test_loader = DataLoader(
        test, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    return train_loader, test_loader


def get_test_tensors(root: Path | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the full MNIST test set as ``(images, labels)`` tensors.

    Convenient for the Streamlit demo where we want O(1) random access.
    """
    _, test = get_mnist_datasets(root=root)
    images = torch.stack([img for img, _ in test])  # (10000, 1, 28, 28)
    labels = torch.tensor([lbl for _, lbl in test], dtype=torch.long)
    return images, labels
