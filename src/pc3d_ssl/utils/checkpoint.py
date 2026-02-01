"""Checkpoint save/load/resume with full state preservation."""

from pathlib import Path

import torch

from .reproducibility import get_rng_state, set_rng_state


def save_checkpoint(
    path: str | Path,
    epoch: int,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    config: dict | None = None,
    **extra,
) -> Path:
    """Save a training checkpoint.

    Args:
        path: Directory or file path. If directory, saves as 'checkpoint_{epoch}.pt'.
        epoch: Current epoch number.
        model: Model to save (handles both regular and MoCo models with queues).
        optimizer: Optimizer state.
        config: Training config dict.
        **extra: Additional items to save (e.g., best_acc, scheduler state).

    Returns:
        Path to saved checkpoint file.
    """
    path = Path(path)
    if path.is_dir() or not path.suffix:
        path.mkdir(parents=True, exist_ok=True)
        path = path / f"checkpoint_{epoch:04d}.pt"
    else:
        path.parent.mkdir(parents=True, exist_ok=True)

    state = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "rng_state": get_rng_state(),
    }
    if config is not None:
        state["config"] = config
    state.update(extra)

    torch.save(state, path)
    return path


def load_checkpoint(
    path: str | Path,
    model: torch.nn.Module | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    device: torch.device | None = None,
    restore_rng: bool = True,
) -> dict:
    """Load a training checkpoint.

    Args:
        path: Path to checkpoint file.
        model: Model to load weights into.
        optimizer: Optimizer to restore state into.
        device: Device to map tensors to.
        restore_rng: Whether to restore RNG states.

    Returns:
        Full checkpoint dict (includes epoch, config, extra items).
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    map_location = device if device else "cpu"
    checkpoint = torch.load(path, map_location=map_location, weights_only=False)

    if model is not None and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])

    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    if restore_rng and "rng_state" in checkpoint:
        set_rng_state(checkpoint["rng_state"])

    return checkpoint


def find_latest_checkpoint(checkpoint_dir: str | Path) -> Path | None:
    """Find the most recent checkpoint in a directory."""
    checkpoint_dir = Path(checkpoint_dir)
    if not checkpoint_dir.exists():
        return None

    checkpoints = sorted(checkpoint_dir.glob("checkpoint_*.pt"))
    return checkpoints[-1] if checkpoints else None
