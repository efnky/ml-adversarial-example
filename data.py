"""MNIST data loading."""

from __future__ import annotations

import os
import ssl
from pathlib import Path

from torch.utils.data import DataLoader
from torchvision import datasets, transforms

DATA_ROOT = Path(os.environ.get("MNIST_ROOT", "data"))


def _ensure_ssl_certificates() -> None:
    """Point Python's default SSL context at certifi's CA bundle.

    Fresh Python installs on macOS ship without root certificates, which makes
    the torchvision MNIST download fail with ``CERTIFICATE_VERIFY_FAILED``.
    On Linux and Windows the system trust store is already used, so this is
    effectively a no-op there.
    """
    try:
        import certifi  # type: ignore
    except ImportError:
        return
    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
    os.environ.setdefault("REQUESTS_CA_BUNDLE", certifi.where())
    ssl._create_default_https_context = lambda: ssl.create_default_context(cafile=certifi.where())


_ensure_ssl_certificates()


def get_loaders(
    batch_size: int = 128,
    num_workers: int = 0,
    root: Path | None = None,
) -> tuple[DataLoader, DataLoader]:
    """Return ``(train_loader, test_loader)`` for MNIST in ``[0, 1]``."""
    root = root or DATA_ROOT
    root.mkdir(parents=True, exist_ok=True)
    transform = transforms.ToTensor()
    train = datasets.MNIST(str(root), train=True, download=True, transform=transform)
    test = datasets.MNIST(str(root), train=False, download=True, transform=transform)
    train_loader = DataLoader(train, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    test_loader = DataLoader(test, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, test_loader
