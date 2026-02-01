# 3D Point Cloud Self-Supervised Contrastive Pretraining — Plan

## Research Question
Can self-supervised contrastive pretraining on 3D point clouds reduce labeled data needs for 3D classification?

## Hypotheses
1. SSL-pretrained encoders outperform training-from-scratch when labeled data is scarce (<10-20% labels)
2. The choice of 3D augmentations (and induced invariances) is the main driver of gains
3. SSL-pretrained embeddings provide better retrieval structure than supervised-from-scratch at equal label budgets
4. SSL improves robustness to noise and partial occlusion; rotation robustness depends on augmentation design

---

## Implementation Checklist

### Phase 0: Project Scaffolding
- [x] Init project with `uv init`, write `pyproject.toml` with cross-platform PyTorch indexes
- [x] Create directory structure (`src/pc3d_ssl/`, `scripts/`, `tests/`, `configs/`)
- [x] Create `CLAUDE.md` with project conventions, build/test/run commands
- [x] Implement `utils/device.py` (device detection, batch size recommendation, MPS fallback)
- [x] Implement `utils/reproducibility.py` (seed setting, deterministic cuDNN)
- [x] Implement `utils/config.py` (YAML loading + CLI overrides)
- [x] Implement `utils/checkpoint.py` (save/load model + optimizer + queue + RNG states)
- [x] Implement `utils/logging.py` (TensorBoard + optional wandb)
- [x] Write `configs/default.yaml` with all hyperparameters
- [x] Run `uv sync` and verify PyTorch imports on target platform

### Phase 1: Data Pipeline
- [x] Implement `data/download.py` — download ModelNet40 HDF5 with checksum verification
- [x] Implement `data/modelnet40.py` — Dataset class (contrastive + supervised modes)
- [x] Implement label-fraction sampler (1%, 5%, 10%, 20%, 50%, 100%) with stratified sampling
- [x] Implement `data/augmentations.py` — all transforms (rotation, jitter, scale, etc.)
- [x] Define augmentation policies P1 (conservative) and P2 (aggressive) in config
- [x] Write `tests/test_augmentations.py`
- [x] Write `tests/test_dataloader.py`

### Phase 2: Encoder Architecture
- [x] Implement `models/pointnet.py` — PointNet encoder (shared MLPs + max-pool)
- [x] Implement `models/projection_head.py` — 2-layer MLP projection
- [x] Implement `models/transformer.py` — lightweight set-attention
- [x] Write `tests/test_models.py`

### Phase 3: Self-Supervised Pretraining
- [x] Implement `ssl/losses.py` — InfoNCE and NT-Xent
- [x] Implement `ssl/moco.py` — MoCo v2 (momentum encoder, queue, InfoNCE)
- [x] Implement `ssl/simclr.py` — SimCLR (optional comparison)
- [x] Implement `scripts/pretrain.py` — training entry point
- [x] Write `tests/test_moco.py`
- [ ] Validate pretraining loop (5 epochs, loss decreases) — requires dataset download

### Phase 4: Evaluation Suite
- [x] Implement `eval/linear_probe.py` — frozen encoder + linear classifier
- [x] Implement `eval/finetune.py` — end-to-end fine-tuning
- [x] Implement `eval/retrieval.py` — k-NN retrieval + metrics
- [x] Implement `eval/robustness.py` — test-time corruptions
- [x] Implement `scripts/evaluate.py` — evaluation entry point

### Phase 5: Augmentation Ablation Study
- [x] Write `configs/augmentation_ablation.yaml` — experiment matrix
- [x] Implement `scripts/ablation.py` — automated ablation runner

### Phase 6: Full Experiments & Analysis
- [ ] Run SSL + linear probe vs. from-scratch at all label fractions
- [ ] Run SSL + fine-tune vs. from-scratch at all label fractions
- [ ] Run robustness comparison
- [ ] Run retrieval evaluation
- [ ] Run PointNet vs. transformer comparison
- [ ] Run SSL objective knobs ablation (tau, embedding dim, queue size)
- [ ] Generate all figures and tables

---

## Key Design Decisions

| Area | Decision | Rationale |
|---|---|---|
| SSL framework | MoCo v2 primary, SimCLR optional | SimCLR needs large batches (4096+); MoCo works at batch 32-64 via queue |
| Default points | 1024 | Memory safety for transformer + MPS; 2048 as optional config |
| Transformer | After PointNet validated | Need working baseline before adding complexity |
| Config system | YAML + CLI overrides | Lightweight, no extra deps (vs. Hydra) |
| Input features | XYZ only | Simplifies augmentations; normals complicate rotation transforms |

## Pitfalls to Watch

1. **MPS compatibility**: some ops may fail on MPS — implement CPU fallback
2. **ModelNet40 size**: only ~9,840 training samples; monitor for pretraining overfitting
3. **Augmentations too destructive**: start conservative (P1), then ramp
4. **Rotation mismatch**: full SO(3) invariance can hurt if downstream expects canonical orientation
5. **Evaluation leakage**: use identical labeled subsets across all methods
6. **SimCLR at small batch size**: expected to underperform; document as finding, not bug
