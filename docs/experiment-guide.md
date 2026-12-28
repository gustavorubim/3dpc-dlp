# PC3D-SSL: 3D Point Cloud Self-Supervised Contrastive Pretraining

> Detailed reference. Run all shell commands from the repository root, not from this docs directory. [Back to README](../README.md).

Self-supervised contrastive pretraining on 3D point clouds to reduce labeled data needs for classification. Uses MoCo v2 as the primary SSL framework with PointNet and lightweight set-transformer encoders, evaluated on ModelNet40.

## Research Question

**Can self-supervised contrastive pretraining on 3D point clouds reduce labeled data needs for 3D classification?**

### Hypotheses

1. SSL-pretrained encoders outperform training-from-scratch when labeled data is scarce (<10–20% labels)
2. The choice of 3D augmentations (and induced invariances) is the main driver of gains
3. SSL-pretrained embeddings provide better retrieval structure than supervised-from-scratch at equal label budgets
4. SSL improves robustness to noise and partial occlusion; rotation robustness depends on augmentation design

## Setup

Requires Python >=3.11, <3.13 and [uv](https://docs.astral.sh/uv/).

```bash
# Install dependencies (auto-selects CUDA 12.4 on Linux/Windows, MPS/CPU on macOS)
uv sync

# Install with dev tools (pytest, ruff)
uv sync --extra dev

# Verify PyTorch
uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.backends.mps.is_available())"
```

## Quick Start

### Full Pipeline

`run_pipeline.py` orchestrates the entire experiment in 5 stages: download dataset → SSL pretrain → evaluate (linear probe, fine-tune, retrieval, robustness) → augmentation ablation → scratch baseline.

```bash
# Run everything (200 pretrain epochs, full evaluation)
uv run python scripts/run_pipeline.py

# Quick validation run (5 pretrain epochs, 10 eval epochs)
uv run python scripts/run_pipeline.py --quick

# Skip specific stages
uv run python scripts/run_pipeline.py --skip_pretrain          # use existing checkpoint
uv run python scripts/run_pipeline.py --skip_ablation          # skip augmentation ablation
uv run python scripts/run_pipeline.py --skip_eval              # skip evaluation suite
uv run python scripts/run_pipeline.py --skip_pretrain --skip_ablation  # combine flags

# Use a custom config
uv run python scripts/run_pipeline.py --config configs/default.yaml --ssl.epochs=50
```

The pipeline prints a summary table at the end showing pass/fail status for each stage and evaluation metrics. Results are saved to `results/`.

### Individual Stages

```bash
# Pretrain with MoCo v2
uv run python scripts/pretrain.py --config configs/default.yaml

# Evaluate (all modes: linear_probe, finetune, retrieval, robustness)
uv run python scripts/evaluate.py --config configs/default.yaml --mode linear_probe
uv run python scripts/evaluate.py --config configs/default.yaml --mode all --checkpoint.resume=checkpoints/checkpoint_0199.pt

# Run augmentation ablation study
uv run python scripts/ablation.py --config configs/augmentation_ablation.yaml
```

### CLI Overrides

Override any config value with dot notation:

```bash
uv run python scripts/pretrain.py --config configs/default.yaml --ssl.epochs=50 --ssl.batch_size=64 --augmentation.policy=P2
```

## Project Structure

```
3dpc/
├── configs/
│   ├── default.yaml                 # Full hyperparameter config
│   └── augmentation_ablation.yaml   # Ablation experiment matrix
├── src/pc3d_ssl/
│   ├── data/
│   │   ├── download.py              # ModelNet40 HDF5 download + cache
│   │   ├── modelnet40.py            # Dataset (contrastive + supervised modes)
│   │   └── augmentations.py         # 8 composable point cloud transforms
│   ├── models/
│   │   ├── pointnet.py              # PointNet encoder (64→128→1024 + max-pool)
│   │   ├── transformer.py           # Set-attention with [CLS] token
│   │   └── projection_head.py       # 2-layer MLP, L2-normalized output
│   ├── ssl/
│   │   ├── losses.py                # InfoNCE, NT-Xent
│   │   ├── moco.py                  # MoCo v2 (momentum encoder + queue)
│   │   └── simclr.py                # SimCLR (optional comparison)
│   ├── eval/
│   │   ├── linear_probe.py          # Frozen encoder + linear classifier
│   │   ├── finetune.py              # End-to-end fine-tuning
│   │   ├── retrieval.py             # k-NN accuracy, Recall@K, mAP
│   │   └── robustness.py            # Test-time corruption evaluation
│   └── utils/
│       ├── device.py                # CUDA > MPS > CPU abstraction
│       ├── config.py                # YAML + CLI overrides
│       ├── checkpoint.py            # Save/load with full RNG state
│       ├── logging.py               # TensorBoard + optional wandb
│       └── reproducibility.py       # Seed management
├── scripts/
│   ├── run_pipeline.py              # Full pipeline orchestrator
│   ├── pretrain.py                  # SSL pretraining entry point
│   ├── evaluate.py                  # Evaluation entry point
│   └── ablation.py                  # Augmentation ablation runner
├── tests/                           # 68 unit tests
├── PLAN.md                          # Research plan + checklist
└── CLAUDE.md                        # Project conventions
```

## Method

### SSL Framework: MoCo v2

MoCo v2 is the primary framework because it works at small batch sizes (32–64) via a momentum-updated queue of negative keys, unlike SimCLR which requires batch sizes of 4096+.

- **Momentum encoder**: exponential moving average (m=0.999) of the query encoder
- **Queue**: FIFO buffer of 4096 negative key embeddings
- **Loss**: InfoNCE with temperature τ=0.07
- **Optimizer**: SGD with momentum 0.9, weight decay 1e-4, cosine LR with warmup

### Encoders

| Encoder | Architecture | Output Dim |
|---|---|---|
| PointNet | Conv1d(3→64→128→1024) + MaxPool | 1024 |
| Set-Transformer | Linear proj + 2-layer multi-head attention + [CLS] token | 1024 |

### Augmentation Policies

| Policy | Transforms | Use Case |
|---|---|---|
| P1 (conservative) | Scale [0.8,1.2] + Translation ±0.1 + Jitter σ=0.01 + Z-rotation ±15° | Default pretraining |
| P2 (aggressive) | SO(3) rotation + Subsample 80% + Dropout 20% + Jitter σ=0.02 + Scale [0.7,1.3] | Ablation comparison |

### Evaluation

- **Linear probe**: freeze encoder, train linear classifier (SGD lr=30, 100 epochs)
- **Fine-tuning**: init from pretrained, train end-to-end (Adam lr=1e-3, 200 epochs)
- **Retrieval**: k-NN accuracy (k=1,5,20), Recall@K, mAP
- **Robustness**: Gaussian noise, point dropout, rotation perturbation (z-axis and SO(3))

All evaluations run at multiple label fractions (1%, 5%, 10%, 20%, 50%, 100%) with 3+ seeds.

## Augmentation Ablation Study

The scientific centerpiece: systematic evaluation of which augmentations matter most.

1. **Single augmentation study** — each of the 8 transforms individually
2. **Combination study** — greedy addition starting from the best single transform
3. **Magnitude study** — vary sigma/range of the top transforms
4. **Comparison** — conservative (P1) vs. aggressive (P2) policies

```bash
uv run python scripts/ablation.py --config configs/augmentation_ablation.yaml
```

Results are saved to `results/ablation/` as both CSV and JSON.

## Testing

```bash
# Run all 68 tests
uv run pytest tests/ -v

# Lint
uv run ruff check src/ tests/ scripts/
```

## Dataset

[ModelNet40](https://modelnet.cs.princeton.edu/) — 12,311 CAD models across 40 categories (9,843 train / 2,468 test). Auto-downloaded as HDF5 files to `~/.cache/pc3d_ssl/` on first use.

## Key Design Decisions

| Decision | Rationale |
|---|---|
| MoCo v2 over SimCLR | Works at batch 32–64 via queue; SimCLR needs 4096+ |
| 1024 points default | Memory-safe for transformer + MPS; 2048 optional |
| XYZ only (no normals) | Simplifies augmentations; normals break under rotation |
| YAML + CLI config | Lightweight, no Hydra dependency |
| PointNet first | Need validated baseline before transformer complexity |
