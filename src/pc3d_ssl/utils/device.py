"""Cross-platform device abstraction: CUDA > MPS > CPU."""

from contextlib import contextmanager
from functools import lru_cache

import torch


@lru_cache(maxsize=1)
def get_device() -> torch.device:
    """Get the best available device with priority: CUDA > MPS > CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_recommended_batch_size(device: torch.device | None = None) -> int:
    """Recommend batch size based on device and available memory."""
    if device is None:
        device = get_device()

    if device.type == "cuda":
        mem_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if mem_gb >= 20:
            return 128
        if mem_gb >= 10:
            return 64
        return 32
    if device.type == "mps":
        return 32
    return 16


@contextmanager
def mps_fallback(device: torch.device):
    """Context manager that falls back to CPU for unsupported MPS operations.

    Usage:
        with mps_fallback(device):
            result = some_operation(tensor.to(device))
    """
    if device.type != "mps":
        yield
        return
    try:
        yield
    except (RuntimeError, NotImplementedError):
        # MPS op not supported; caller should handle by moving to CPU
        raise MPSFallbackError(
            "Operation not supported on MPS. Use tensor.cpu() as fallback."
        )


class MPSFallbackError(RuntimeError):
    """Raised when an MPS operation fails and needs CPU fallback."""

    pass


def to_device(tensor: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Move tensor to device with MPS safety."""
    try:
        return tensor.to(device)
    except (RuntimeError, NotImplementedError):
        if device.type == "mps":
            return tensor.cpu()
        raise
