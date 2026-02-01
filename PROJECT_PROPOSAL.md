# Project Proposal: Self-Supervised Contrastive Pretraining on 3D Point Clouds for Label-Efficient Classification

**CS 7643 Deep Learning — Group Project Proposal**

**Team Members:** [Your Name Here]

---

## 1. Introduction

*What did you try to do? Describe your task using absolutely no jargon. (5 pts)*

Labeling 3D objects is expensive—someone must manually annotate each 3D shape with its category (e.g., "chair," "airplane," "table"). This project asks: **can a model learn useful representations of 3D shapes without any labels, so that when labels are scarce, it still classifies accurately?**

We train a neural network to look at two randomly distorted versions of the same 3D shape and learn to recognize that they depict the same object. This is done without any category labels. After this "pretraining" phase, we attach a simple classifier and evaluate how well it works when only 1%, 5%, 10%, or 100% of labels are available. The goal is to show that self-supervised pretraining dramatically reduces the number of labels needed for accurate 3D object classification.

---

## 2. Background & Related Work

*How is it done today, and what are the limits of current practice? (5 pts)*

### Current Approaches

**Supervised 3D classification** trains directly on labeled data. Pioneering architectures include:

- **PointNet** (Qi et al., 2017): Processes raw point clouds via shared MLPs and global max-pooling. Simple and effective, but treats each point independently—no local structure.
- **PointNet++** (Qi et al., 2017): Adds hierarchical grouping for local features. Better performance but more complex.
- **DGCNN** (Wang et al., 2019): Constructs dynamic k-NN graphs in feature space. Strong results but computationally heavier.
- **Point Transformer** (Zhao et al., 2021): Applies self-attention to point clouds. State-of-the-art accuracy but requires large labeled datasets.

**Self-supervised learning (SSL) in 2D** has been transformative:

- **SimCLR** (Chen et al., 2020): Contrastive learning using in-batch negatives. Requires very large batches (4096+).
- **MoCo v2** (He et al., 2020; Chen et al., 2020): Momentum-based contrastive learning with a queue of negatives. Works at small batch sizes.
- **BYOL** (Grill et al., 2020), **SimSiam** (Chen & He, 2021): Non-contrastive methods that avoid negative pairs.

**SSL for 3D point clouds** is less explored:

- **PointContrast** (Xie et al., 2020): Contrastive learning on 3D scene-level data, not object-level.
- **CrossPoint** (Afham et al., 2022): Cross-modal contrastive learning between 3D and 2D.
- **Point-MAE** (Pang et al., 2022): Masked autoencoding for point clouds.

### Limitations of Current Practice

1. **Label dependence:** Most high-performing 3D classifiers require full supervision on datasets like ModelNet40 (9,843 training shapes across 40 categories). Collecting such labels for real-world 3D scans (LiDAR, depth sensors) is prohibitively expensive.
2. **Large batch requirements:** SimCLR-style SSL requires batch sizes of 4096+ for sufficient negatives, making it impractical on consumer hardware.
3. **Augmentation design:** 3D augmentations are less well-understood than 2D. Naively rotating or scaling point clouds can collapse representations or lose geometric structure.
4. **Compute constraints:** Many research groups lack multi-GPU clusters, limiting which SSL methods are feasible.

---

## 3. Motivation & Impact

*Who cares? If you are successful, what difference will it make? (5 pts)*

### Why This Matters

1. **Reducing annotation cost:** 3D labeling is 5-10× more expensive than 2D image labeling due to the need for specialized tools and domain expertise. If SSL pretraining can achieve 90% of supervised accuracy with only 10% of labels, the practical impact on fields like autonomous driving, robotics, and medical imaging is substantial.

2. **Democratizing 3D understanding:** MoCo v2's ability to work at batch sizes of 32-64 means researchers with a single GPU (or even Apple Silicon) can perform competitive SSL pretraining. This lowers the barrier to entry significantly.

3. **Understanding augmentation design:** Our ablation study systematically evaluates which 3D augmentations matter most for contrastive learning. This provides actionable guidance for the community—practitioners can select augmentation policies based on evidence rather than heuristics.

4. **Bridging 2D and 3D SSL:** By adapting MoCo v2 (designed for 2D images) to 3D point clouds, we investigate how well contrastive learning principles transfer across modalities. Insights here inform future work on other 3D data types (meshes, voxels, implicit representations).

### Who Benefits

- **Robotics engineers** deploying 3D perception with limited labeled data from new environments.
- **Medical imaging researchers** working with 3D organ/tissue scans where expert annotation is scarce.
- **Autonomous driving teams** needing LiDAR object classification with minimal manual labeling.
- **The academic community** seeking reproducible, hardware-efficient SSL baselines for 3D data.

---

## 4. Dataset

*What data will you use? Provide a Datasheets for Datasets–style description. (5 pts)*

### ModelNet40

| Property | Details |
|---|---|
| **Name** | ModelNet40 (Wu et al., 2015) |
| **Source** | Princeton Shape Benchmark, 3D Warehouse |
| **Size** | 12,311 CAD models (9,843 train / 2,468 test) |
| **Classes** | 40 object categories (airplane, bathtub, bed, bench, bookshelf, bottle, bowl, car, chair, cone, cup, curtain, desk, door, dresser, flower pot, glass box, guitar, keyboard, lamp, laptop, mantel, monitor, night stand, person, piano, plant, radio, range hood, sink, sofa, stairs, stool, table, tent, toilet, tv stand, vase, wardrobe, xbox) |
| **Format** | HDF5 files containing pre-sampled point clouds |
| **Points per shape** | 2,048 (we subsample to **1,024**) |
| **Coordinates** | XYZ only (no normals or color) |
| **Preprocessing** | Unit-sphere normalization: center at centroid, scale so max distance from center = 1.0 |
| **Class balance** | Imbalanced; ranges from ~64 samples (flower pot) to ~889 (dresser) |
| **License** | Research use |
| **Download** | Auto-downloaded to `~/.cache/pc3d_ssl/` with SHA256 verification |

### Data Splits

- **Training set** (9,843 shapes): Used for both SSL pretraining (no labels used) and downstream supervised training (with label subsampling).
- **Test set** (2,468 shapes): Held out for all evaluation metrics. Never seen during pretraining.

### Label Fraction Protocol

For low-label evaluation, we use stratified sampling to ensure balanced class representation:

| Fraction | Training Samples | Samples per Class (avg) |
|---|---|---|
| 1% | ~98 | ~2.5 |
| 5% | ~492 | ~12.3 |
| 10% | ~984 | ~24.6 |
| 20% | ~1,969 | ~49.2 |
| 50% | ~4,922 | ~123 |
| 100% | 9,843 | ~246 |

All experiments at each fraction are repeated with 3 random seeds and results reported as mean ± std.

---

## 5. Approach

*What did you do exactly? How did you do it? What is the justification? Is there anything new in your approach? (10 pts)*

### 5.1 Overall Framework

We adapt **MoCo v2** (Momentum Contrast v2) for 3D point cloud self-supervised pretraining. The framework has three stages:

```
Stage 1: Self-Supervised Pretraining (no labels)
  Input point cloud → Two augmented views → Encoder → Projection → Contrastive loss

Stage 2: Linear Probe (frozen encoder + linear classifier)
  Pretrained encoder (frozen) → Linear layer → Cross-entropy on labeled subset

Stage 3: Fine-tuning (unfrozen encoder + classifier)
  Pretrained encoder (trainable) → Linear layer → Cross-entropy on labeled subset
```

### 5.2 MoCo v2 for Point Clouds

MoCo v2 maintains two encoders:

- **Query encoder** `f_q`: Trained via backpropagation.
- **Momentum encoder** `f_k`: Updated as an exponential moving average (EMA) of `f_q`.

A **FIFO queue** of size 4,096 stores recent embeddings from the momentum encoder, providing a large pool of negatives without requiring large batch sizes.

**Forward pass:**
1. Sample a point cloud `x` from the training set (no label needed).
2. Generate two augmented views: `x_1 = t_1(x)`, `x_2 = t_2(x)`.
3. Compute query embedding: `q = g_q(f_q(x_1))` where `g_q` is the projection head.
4. Compute key embedding (no gradient): `k = g_k(f_k(x_2))`.
5. Compute InfoNCE loss treating `(q, k)` as positive and queue entries as negatives.
6. Update momentum encoder: `θ_k ← 0.999 · θ_k + 0.001 · θ_q`.
7. Enqueue `k`, dequeue oldest entries.

**Loss function (InfoNCE):**

```
L = -log( exp(q · k+ / τ) / Σ_i exp(q · k_i / τ) )
```

where `τ = 0.07` is the temperature, `k+` is the positive key, and `{k_i}` includes `k+` plus all 4,096 queue negatives.

### 5.3 Encoder Architecture

**Primary: PointNet**

| Layer | Input → Output | Details |
|---|---|---|
| MLP 1 | (B, N, 3) → (B, N, 64) | Conv1d + BatchNorm + ReLU |
| MLP 2 | (B, N, 64) → (B, N, 128) | Conv1d + BatchNorm + ReLU |
| MLP 3 | (B, N, 128) → (B, N, 1024) | Conv1d + BatchNorm + ReLU |
| Max Pool | (B, N, 1024) → (B, 1024) | Global max-pooling over N points |

- **Input:** (B, 1024, 3) — batch of point clouds with 1,024 points in XYZ.
- **Output:** (B, 1024) — global feature vector per point cloud.
- **Optional T-Net:** Spatial transformer predicting a 3×3 alignment matrix (disabled by default for simplicity).

**Secondary: Set Transformer**

| Layer | Input → Output | Details |
|---|---|---|
| Input projection | (B, N, 3) → (B, N, 256) | Linear projection |
| [CLS] token | — | Learnable token prepended |
| Transformer ×2 | (B, N+1, 256) | Pre-norm, 4-head self-attention |
| Output projection | (B, 256) → (B, 1024) | Linear from [CLS] token |

- No positional encoding (point clouds are unordered sets).
- Pre-norm (LayerNorm before attention) for stable training.

### 5.4 Projection Head

A 2-layer MLP maps encoder features to the contrastive embedding space:

```
1024 → 1024 (BatchNorm + ReLU) → 128 (L2 normalize)
```

The projection head is discarded after pretraining—only the encoder is transferred.

### 5.5 Augmentation Strategies

We define two augmentation policies and conduct a systematic ablation:

**Policy P1 (Conservative):**
1. RandomScale (0.8–1.2)
2. RandomTranslation (magnitude 0.1)
3. RandomJitter (σ=0.01, clip=0.05)
4. RandomRotation (z-axis, ±15°)

**Policy P2 (Aggressive):**
1. RandomRotation (full SO(3), ±180°)
2. RandomSubsample (keep 80%)
3. RandomPointDropout (drop up to 20%)
4. RandomJitter (σ=0.02, clip=0.1)
5. RandomScale (0.7–1.3)

Additional augmentations available for ablation: RandomShear, LocalPatchDropout.

### 5.6 What Is Novel

While MoCo v2 and PointNet are established methods, our contribution is the **systematic study of their combination** for label-efficient 3D classification:

1. **Adapting MoCo v2 to raw point clouds** with point-cloud-specific augmentations (as opposed to voxel or multi-view approaches).
2. **Comprehensive augmentation ablation** (21 experiments) testing individual augmentations, combinations, and magnitude variations.
3. **Hardware-efficient design** validated on Apple Silicon (MPS), making 3D SSL accessible without GPUs.
4. **Multi-faceted evaluation** beyond accuracy: retrieval quality, robustness to corruptions, and label efficiency curves.

### 5.7 Training Hyperparameters

| Parameter | Value |
|---|---|
| Optimizer | SGD (momentum=0.9, weight_decay=1e-4) |
| Learning rate | 0.03 with 10-epoch linear warmup + cosine decay |
| Batch size | Auto (32 on MPS, 64 on GPU, 16 on CPU) |
| Pretraining epochs | 200 |
| Queue size | 4,096 |
| Momentum coefficient | 0.999 |
| Temperature τ | 0.07 |
| Projection dim | 128 |
| Feature dim | 1,024 |
| Seed | 42 (deterministic mode) |

---

## 6. Anticipated Challenges

*What problems do you anticipate? (5 pts)*

1. **Augmentation collapse:** If augmentations are too weak, the model learns trivial shortcuts (e.g., memorizing point positions). If too aggressive, the two views share no meaningful information and learning fails. Our ablation study directly addresses this by systematically varying augmentation strength.

2. **Small dataset size:** ModelNet40 has only ~10K training shapes—orders of magnitude smaller than ImageNet (1.2M). The momentum queue (4,096 entries) may recycle stale negatives more frequently, potentially degrading learning. We monitor queue diversity and loss convergence.

3. **MPS compatibility:** Apple Silicon's MPS backend has known limitations with certain PyTorch operations (e.g., some scatter/gather ops, complex indexing). We implement `mps_fallback()` context managers to gracefully fall back to CPU for unsupported operations.

4. **Class imbalance:** ModelNet40 has a 14:1 imbalance ratio between largest and smallest classes. For the 1% label fraction (~2.5 samples/class), some classes may have 0-1 samples. Our stratified `LabelFractionSampler` ensures at least 1 sample per class.

5. **Representation collapse:** A known failure mode in contrastive learning where all embeddings converge to a constant vector. MoCo v2's momentum encoder and queue mechanism mitigate this, but we monitor embedding std deviation during training.

6. **Hyperparameter sensitivity:** Temperature τ and momentum coefficient are critical for MoCo v2 performance. We use established defaults (τ=0.07, m=0.999) from the original paper but may need tuning for the 3D domain.

---

## 7. Evaluation Plan

*How will you measure success? What experiments will you run? (10 pts)*

### 7.1 Baselines

| Baseline | Description |
|---|---|
| **Random init** | PointNet trained from scratch (no pretraining) |
| **Supervised 100%** | PointNet trained with all labels (upper bound) |
| **MoCo v2 pretrained** | Our method |

### 7.2 Primary Metrics

**Linear Probe Accuracy** (frozen encoder + linear head):
- Label fractions: 1%, 5%, 10%, 20%, 50%, 100%
- 3 seeds per fraction, report mean ± std
- SGD, lr=30.0, 100 epochs, cosine schedule

**Fine-tuning Accuracy** (unfrozen encoder):
- Same label fractions and seed protocol
- Adam, lr=0.001, 200 epochs

### 7.3 Secondary Metrics

**Retrieval Quality:**
- k-NN accuracy (k=1, 5, 20) in embedding space
- Recall@K (K=1, 5, 10)
- Mean Average Precision (mAP)

**Robustness to Corruptions:**
- Gaussian noise: σ ∈ {0.01, 0.02, 0.05, 0.1}
- Point dropout: ratio ∈ {0.1, 0.3, 0.5}
- Z-axis rotation: angle ∈ {15°, 30°, 45°, 90°, 180°}
- SO(3) rotation: angle ∈ {15°, 30°, 45°, 90°, 180°}

### 7.4 Ablation Study

**Augmentation ablation** (21 experiments):
- Individual augmentations: jitter only, scale only, rotation (z) only, rotation (SO3) only, translation only, dropout only, subsample only
- Combinations: scale+jitter, scale+jitter+translate, scale+jitter+rotate(z)
- Full policies: P1 (conservative), P2 (aggressive)
- Magnitude variations: jitter low/high, scale narrow/wide, rotation small/large
- Each with 50 pretrain epochs → linear probe + retrieval evaluation

### 7.5 Encoder Comparison

- PointNet vs. Set Transformer (2-layer, 4-head, dim=256)
- Same pretraining protocol, compare downstream accuracy and training efficiency

### 7.6 Success Criteria

We consider the project successful if:

1. **Label efficiency:** MoCo v2 pretrained encoder achieves ≥ 80% of supervised accuracy using only 10% of labels.
2. **Representation quality:** Linear probe with 100% labels is within 5% of fine-tuned performance.
3. **Robustness:** Pretrained representations show ≤ 10% accuracy drop under moderate corruptions (σ=0.02 noise, 30° rotation).
4. **Augmentation insights:** Ablation reveals statistically significant differences between augmentation policies.

---

## 8. Planned Figures & Tables

*What visualizations will you produce? (5 pts)*

### Figures

1. **Architecture diagram:** End-to-end MoCo v2 pipeline showing query/momentum encoders, projection heads, queue, and loss computation.
2. **Augmentation visualization:** Side-by-side point cloud renderings showing original and augmented views under P1 and P2 policies.
3. **Label efficiency curve:** Accuracy (y-axis) vs. label fraction (x-axis) for pretrained vs. random init, with error bars.
4. **Training curves:** Pretraining loss over epochs; downstream accuracy over epochs.
5. **t-SNE / UMAP embedding visualization:** 2D projection of learned features colored by class, comparing pretrained vs. random init.
6. **Retrieval examples:** Query point cloud with top-5 retrieved neighbors, showing qualitative retrieval quality.
7. **Robustness curves:** Accuracy vs. corruption severity for each corruption type.
8. **Augmentation ablation bar chart:** Linear probe accuracy for each augmentation configuration.

### Tables

1. **Main results table:** Linear probe and fine-tuning accuracy at each label fraction for all methods.
2. **Retrieval metrics table:** k-NN accuracy, Recall@K, and mAP for pretrained vs. baselines.
3. **Robustness summary table:** Clean accuracy, mean corrupted accuracy, worst-case accuracy, relative drop.
4. **Augmentation ablation table:** Full results of 21 ablation experiments with accuracy and retrieval metrics.
5. **Encoder comparison table:** PointNet vs. Transformer across all evaluation metrics.
6. **Hyperparameter table:** Complete listing of all training hyperparameters.

---

## 9. Deep Learning Analysis

*Demonstrate understanding of deep learning concepts. (5 pts)*

### Problem Structure ↔ Model Structure

3D point clouds are **unordered sets** of (x, y, z) coordinates. This dictates our architectural choices:
- **PointNet** uses shared MLPs (treating each point independently) followed by a symmetric aggregation function (max-pooling) to achieve permutation invariance.
- **Set Transformer** uses self-attention (inherently permutation-equivariant) with no positional encoding, aggregating via a learned [CLS] token.
- Both architectures respect the key inductive bias: the representation should not depend on point ordering.

### Learned vs. Non-Learned Components

| Component | Learned? | Details |
|---|---|---|
| Encoder weights (MLPs, attention) | Yes | Backbone parameters, ~1M for PointNet |
| Projection head | Yes | Discarded after pretraining |
| Momentum encoder | No (EMA) | Copy updated via θ_k ← 0.999·θ_k + 0.001·θ_q |
| Augmentations | No | Fixed stochastic transforms (rotate, jitter, scale) |
| Global max-pooling | No | Symmetric aggregation, no parameters |
| Unit-sphere normalization | No | Preprocessing, center + scale |
| L2 normalization | No | Applied to projection output |

### Input/Output Representations

- **Input:** (B, 1024, 3) tensor — B point clouds, each with 1,024 points in 3D Cartesian coordinates. Preprocessed via unit-sphere normalization.
- **Encoder output:** (B, 1024) tensor — global feature vector per point cloud.
- **Projection output:** (B, 128) tensor — L2-normalized embedding for contrastive learning.
- **Downstream output:** (B, 40) logits — one per class for ModelNet40 classification.

### Loss Functions

- **Pretraining (InfoNCE):** Cross-entropy loss over a (1 + 4096)-way classification: the positive pair should have higher similarity than all 4,096 negatives. Temperature τ=0.07 sharpens the distribution.
- **Downstream (Cross-Entropy):** Standard categorical cross-entropy for 40-class classification.

### Overfitting & Generalization

- **Pretraining:** SSL on the full training set without labels. Overfitting risk is low because the task is defined by augmentations (infinite virtual examples), not a fixed label set.
- **Low-label regime:** High overfitting risk (e.g., 98 samples for 40 classes at 1%). SSL pretraining provides a strong initialization that regularizes downstream training.
- **Evaluation:** We report test set accuracy and use multiple seeds to measure variance.

### Hyperparameters & Optimizer

- **SGD** for pretraining (standard for contrastive learning; Adam can destabilize MoCo).
- **Linear warmup** (10 epochs) prevents early training instability from large initial gradients.
- **Cosine annealing** provides smooth learning rate decay without manual scheduling.
- **Adam** for fine-tuning (standard for transfer learning with smaller learning rates).
- Key hyperparameters: τ=0.07 (controls contrastive loss sharpness), m=0.999 (momentum encoder update speed), queue_size=4096 (number of negatives).

### Deep Learning Framework

- **PyTorch** as the primary framework.
- **TensorBoard** for training visualization; optional **Weights & Biases** integration.
- **No external DL libraries** (no Hydra, no PyTorch Lightning)—all training loops are explicit.

### Existing Code/Models Used

- PointNet architecture adapted from the original PointNet paper (Qi et al., 2017).
- MoCo v2 framework adapted from the original implementation (He et al., 2020; Chen et al., 2020).
- ModelNet40 dataset (Wu et al., 2015).
- All code is custom-written for this project; no pretrained weights are used.

---

## 10. Timeline & Milestones

| Phase | Tasks |
|---|---|
| **Phase 1: Foundation** | Dataset pipeline, PointNet encoder, augmentation transforms, unit tests |
| **Phase 2: SSL Framework** | MoCo v2 implementation, InfoNCE loss, pretraining loop, checkpoint system |
| **Phase 3: Evaluation** | Linear probe, fine-tuning, retrieval, robustness evaluators |
| **Phase 4: Experiments** | Full pretraining, label efficiency curves, augmentation ablation |
| **Phase 5: Analysis** | Transformer encoder comparison, visualization, report writing |

---

## 11. References

1. Qi, C. R., Su, H., Mo, K., & Guibas, L. J. (2017). PointNet: Deep learning on point sets for 3D classification and segmentation. *CVPR*.
2. Qi, C. R., Yi, L., Su, H., & Guibas, L. J. (2017). PointNet++: Deep hierarchical feature learning on point sets in a metric space. *NeurIPS*.
3. He, K., Fan, H., Wu, Y., Xie, S., & Girshick, R. (2020). Momentum contrast for unsupervised visual representation learning. *CVPR*.
4. Chen, X., Fan, H., Girshick, R., & He, K. (2020). Improved baselines with momentum contrastive learning. *arXiv:2003.04297*.
5. Chen, T., Kornblith, S., Norouzi, M., & Hinton, G. (2020). A simple framework for contrastive learning of visual representations. *ICML*.
6. Wu, Z., Song, S., Khosla, A., Yu, F., Zhang, L., Tang, X., & Xiao, J. (2015). 3D ShapeNets: A deep representation for volumetric shapes. *CVPR*.
7. Wang, Y., Sun, Y., Liu, Z., Sarma, S. E., Bronstein, M. M., & Solomon, J. M. (2019). Dynamic graph CNN for learning on point clouds. *ACM TOG*.
8. Zhao, H., Jiang, L., Jia, J., Torr, P., & Koltun, V. (2021). Point Transformer. *ICCV*.
9. Xie, S., Gu, J., Guo, D., Qi, C. R., Guibas, L., & Litany, O. (2020). PointContrast: Unsupervised pre-training for 3D point cloud understanding. *ECCV*.
10. Afham, M., Dissanayake, I., Kumara, D., Thilakarathna, D., & Rodrigo, R. (2022). CrossPoint: Self-supervised cross-modal contrastive learning for 3D point cloud understanding. *CVPR*.
11. Pang, Y., Wang, W., Tay, F. E., Liu, W., Tian, Y., & Yuan, L. (2022). Masked autoencoders for point cloud self-supervised learning. *ECCV*.
12. Grill, J. B., et al. (2020). Bootstrap your own latent: A new approach to self-supervised learning. *NeurIPS*.
13. Chen, X., & He, K. (2021). Exploring simple Siamese representation learning. *CVPR*.
14. Gebru, T., et al. (2021). Datasheets for Datasets. *Communications of the ACM*.

---

## 12. Team Contributions

| Member | Contributions |
|---|---|
| [Your Name] | Solo project: all implementation, experiments, analysis, and writing |

---

## 13. Proposal Checklist

- [x] **Introduction** — Plain-language problem statement, no jargon (5 pts)
- [x] **Background** — Current approaches and their limitations (5 pts)
- [x] **Motivation** — Why this matters, who benefits (5 pts)
- [x] **Dataset** — ModelNet40 described in Datasheets style (5 pts)
- [x] **Approach** — MoCo v2 + PointNet detailed with justification (10 pts)
- [x] **Anticipated challenges** — Concrete problems identified (5 pts)
- [x] **Evaluation plan** — Metrics, experiments, baselines, success criteria (10 pts)
- [x] **Planned figures/tables** — 8 figures, 6 tables listed (5 pts)
- [x] **DL analysis** — All 8 DL concepts addressed (5 pts)
- [x] **Timeline** — Phased milestones
- [x] **References** — 14 relevant papers cited
- [x] **Team contributions** — Table included
- **Total rubric coverage: 60/60 points addressed**
