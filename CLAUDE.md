# PC3D-SSL: 3D Point Cloud Self-Supervised Contrastive Pretraining

## Project Overview
Self-supervised contrastive pretraining on 3D point clouds (ModelNet40) to reduce labeled data needs for classification. Uses MoCo v2 as the primary SSL framework with PointNet and lightweight transformer encoders.

## Build & Run Commands

```bash
# Install dependencies
uv sync

# Install with dev tools
uv sync --extra dev

# Run tests
uv run pytest tests/ -v

# Lint
uv run ruff check src/ tests/ scripts/

# Verify PyTorch installation
uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.backends.mps.is_available())"

# Run full pipeline (download → pretrain → evaluate → ablation)
uv run python scripts/run_pipeline.py

# Quick validation run (5 pretrain epochs)
uv run python scripts/run_pipeline.py --quick

# Pretrain (MoCo v2)
uv run python scripts/pretrain.py --config configs/default.yaml

# Evaluate
uv run python scripts/evaluate.py --config configs/default.yaml --mode linear_probe

# Run augmentation ablation
uv run python scripts/ablation.py --config configs/augmentation_ablation.yaml
```

## Project Conventions

- **Config**: YAML configs in `configs/` with CLI overrides (no Hydra). Access via `utils/config.py`.
- **Device**: Use `utils/device.py:get_device()` for cross-platform support (CUDA > MPS > CPU).
- **Reproducibility**: Always call `set_seed()` from `utils/reproducibility.py` before training.
- **Checkpoints**: Saved to `checkpoints/` dir, include model + optimizer + queue + RNG states.
- **Logging**: TensorBoard by default (`runs/` dir), optional wandb with `--wandb` flag.
- **Data**: ModelNet40 HDF5 cached at `~/.cache/pc3d_ssl/`. Auto-downloaded on first use.
- **Points**: Default 1024 points, XYZ only (no normals). Unit-sphere normalized.
- **SSL**: MoCo v2 primary (works at batch 32-64 via queue). SimCLR optional (needs large batches).
- **Testing**: `pytest` for unit tests, `ruff` for linting.

## Architecture

```
src/pc3d_ssl/
  data/        # Dataset, download, augmentations
  models/      # PointNet, transformer, projection head
  ssl/         # MoCo v2, SimCLR, losses
  eval/        # Linear probe, finetune, retrieval, robustness
  utils/       # Device, config, checkpoint, logging, reproducibility
scripts/       # pretrain.py, evaluate.py, ablation.py
configs/       # YAML configs
tests/         # Unit tests
```

## Key Design Decisions

- MoCo v2 over SimCLR: works at small batch sizes (32-64) via momentum queue
- 1024 points default: memory-safe for transformer + MPS
- PointNet first, transformer after validation: need working baseline before complexity
- XYZ only: simplifies augmentations (normals complicate rotation transforms)
- YAML + CLI overrides: lightweight config, no extra deps
