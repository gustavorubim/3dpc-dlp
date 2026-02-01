# Self-Supervised Contrastive Pretraining on 3D Point Clouds for Label-Efficient Classification

**CS 7643 Deep Learning — Final Report**

**[Your Name Here]**

---

## Abstract

We investigate whether self-supervised contrastive pretraining can reduce the labeled data requirements for 3D point cloud classification. We adapt Momentum Contrast v2 (MoCo v2) to operate directly on raw point clouds, using PointNet and a lightweight Set Transformer as encoders. Our approach pretrains on the full ModelNet40 training set without labels, then evaluates downstream classification accuracy when only 1–100% of labels are available. We conduct a systematic ablation over 21 augmentation configurations to determine which 3D geometric transforms drive contrastive learning performance. We further evaluate representation quality through nearest-neighbor retrieval and robustness to test-time corruptions including noise, point dropout, and arbitrary rotations.

<!--
TODO: Add 1-2 sentences summarizing key quantitative findings once results are available.
e.g., "Our pretrained PointNet achieves X% linear probe accuracy with only 10% of labels,
compared to Y% for a randomly initialized baseline—closing Z% of the gap to full supervision."
-->

---

## 1. Introduction

Classifying 3D objects from point clouds is important for robotics, autonomous driving, and augmented reality. Modern deep learning approaches achieve strong accuracy on benchmarks like ModelNet40, but they require thousands of labeled examples per category. Labeling 3D shapes is expensive: unlike 2D images where crowdworkers can quickly tag photos, 3D annotation requires spatial reasoning, specialized tools, and sometimes domain expertise. In practice, unlabeled 3D data is far more abundant than labeled data—LiDAR sensors, depth cameras, and CAD repositories generate massive volumes of unannotated point clouds.

Self-supervised learning (SSL) offers a path forward: train a neural network to learn useful representations from unlabeled data, then transfer those representations to downstream tasks where labels are scarce. This paradigm has been transformative in 2D computer vision, where methods like MoCo v2 [3, 4] and SimCLR [5] learn representations that rival supervised pretraining. However, adapting these methods to 3D point clouds raises open questions. Point clouds are unordered sets of coordinates—fundamentally different from pixel grids—and require different augmentation strategies, architectures, and design considerations.

In this work, we apply MoCo v2 to raw 3D point clouds and conduct a systematic study of the factors that determine SSL effectiveness in this domain. We focus on three questions:

1. **Label efficiency:** How much does SSL pretraining reduce the number of labels needed for competitive classification accuracy?
2. **Augmentation design:** Which 3D geometric transformations matter most for contrastive learning, and how sensitive is performance to augmentation strength?
3. **Representation quality:** Do SSL-pretrained features yield better retrieval structure and robustness than features trained from scratch?

Our contributions are: (i) an adaptation of MoCo v2 to raw point clouds that works at batch sizes of 32–64, making it accessible on consumer hardware including Apple Silicon; (ii) a comprehensive augmentation ablation across 21 configurations; and (iii) a multi-faceted evaluation covering label efficiency, retrieval quality, and corruption robustness.

---

## 2. Related Work

**Supervised 3D classification.** PointNet [1] introduced direct processing of raw point clouds via shared MLPs and global max-pooling, achieving permutation invariance through the symmetric aggregation function. PointNet++ [2] added hierarchical local grouping for improved local feature capture. DGCNN [7] constructs dynamic graphs in feature space, and Point Transformer [8] applies self-attention mechanisms. All these methods assume full supervision and degrade when labels are limited.

**Self-supervised learning in 2D.** Contrastive SSL methods learn representations by pulling together augmented views of the same image and pushing apart views of different images. SimCLR [5] uses in-batch negatives but requires very large batch sizes (4,096+) for sufficient negative diversity. MoCo v2 [3, 4] decouples batch size from the number of negatives via a momentum-updated encoder and a FIFO queue, enabling effective training at batch sizes of 32–256. Non-contrastive methods like BYOL [12] and SimSiam [13] avoid negatives entirely but require careful architectural design to prevent collapse.

**SSL for 3D point clouds.** PointContrast [9] performs contrastive learning on scene-level 3D data using corresponding points across views, targeting 3D scene understanding rather than object classification. CrossPoint [10] combines cross-modal (3D–2D) contrastive learning with intra-modal objectives. Point-MAE [11] applies masked autoencoding to point cloud patches. These approaches either require multi-view or multi-modal data, operate at the scene level, or use patch-based tokenization that adds architectural complexity. Our work studies a simpler setting—single-object point clouds with geometric augmentations—and focuses on understanding which augmentation design choices drive downstream performance.

---

## 3. Dataset

We use **ModelNet40** [6], a standard benchmark for 3D object classification containing 12,311 CAD models across 40 categories.

| Property | Value |
|---|---|
| Training samples | 9,843 |
| Test samples | 2,468 |
| Categories | 40 (airplane, chair, table, …) |
| Points per shape | 2,048 (subsampled to 1,024) |
| Coordinates | XYZ only (no normals) |
| Normalization | Unit-sphere (centroid-centered, max radius = 1) |
| Class balance | Imbalanced (64–889 samples per class) |

For low-label evaluation, we subsample the training set at fractions of 1%, 5%, 10%, 20%, 50%, and 100%. A stratified sampler ensures balanced class representation at each fraction, guaranteeing at least one sample per class. All experiments at each fraction are repeated across 3 random seeds with results reported as mean ± standard deviation.

Importantly, during self-supervised pretraining, **no labels are used**—the entire training set serves as unlabeled data for contrastive learning.

---

## 4. Approach

### 4.1 MoCo v2 for Point Clouds

We adopt MoCo v2 [3, 4] as our SSL framework due to its ability to operate effectively at small batch sizes. The method maintains two encoders:

- A **query encoder** $f_q$ with projection head $g_q$, updated by gradient descent.
- A **momentum encoder** $f_k$ with projection head $g_k$, updated as an exponential moving average (EMA):

$$\theta_k \leftarrow m \cdot \theta_k + (1 - m) \cdot \theta_q, \quad m = 0.999$$

A FIFO **queue** of size $K = 4{,}096$ stores recent key embeddings, providing a large and consistent pool of negatives independent of the batch size.

**Training procedure.** Given an unlabeled point cloud $\mathbf{x}$, we generate two augmented views $\mathbf{x}_1 = t_1(\mathbf{x})$ and $\mathbf{x}_2 = t_2(\mathbf{x})$. The query and key embeddings are:

$$q = g_q(f_q(\mathbf{x}_1)), \quad k = g_k(f_k(\mathbf{x}_2))$$

The **InfoNCE loss** treats the query–key pair as positive and all queue entries as negatives:

$$\mathcal{L} = -\log \frac{\exp(q \cdot k_+ / \tau)}{\sum_{i=0}^{K} \exp(q \cdot k_i / \tau)}$$

where $\tau = 0.07$ is the temperature and $\{k_i\}$ includes the positive key and $K$ queue entries. After each forward pass, the key is enqueued and the oldest entry dequeued.

### 4.2 Encoder Architectures

**PointNet encoder.** Our primary encoder follows the PointNet [1] architecture. It processes each point independently through three shared MLP layers (Conv1d): $3 \to 64 \to 128 \to 1024$, each followed by batch normalization and ReLU. A global max-pooling operation over all $N = 1{,}024$ points produces a single 1024-dimensional feature vector. Max-pooling is the key to permutation invariance: regardless of point ordering, the same global features are extracted.

**Set Transformer encoder.** As an alternative, we implement a lightweight Set Transformer with a linear input projection ($3 \to 256$), a learnable [CLS] token, and 2 pre-norm transformer layers with 4-head self-attention. The [CLS] token output is projected to 1024 dimensions. Crucially, we use **no positional encoding** since point clouds are unordered sets—any position-dependent encoding would break the permutation invariance property.

**Projection head.** A 2-layer MLP maps encoder features to the contrastive embedding space: $1024 \to 1024$ (BatchNorm + ReLU) $\to 128$ (L2 normalize). Following standard practice [3, 5], the projection head is discarded after pretraining—only the encoder is transferred to downstream tasks.

### 4.3 Augmentation Strategies

Augmentation design is critical in contrastive learning: the augmentations define the invariances the model learns. We implement eight 3D geometric transforms and study two curated policies:

| Transform | Parameters | Effect |
|---|---|---|
| RandomScale | range [0.8, 1.2] | Size invariance |
| RandomTranslation | magnitude 0.1 | Position invariance |
| RandomJitter | σ=0.01, clip=0.05 | Noise robustness |
| RandomRotation (z) | ±15° | Upright rotation invariance |
| RandomRotation (SO(3)) | ±180° | Full rotation invariance |
| RandomSubsample | keep 80% | Density invariance |
| RandomPointDropout | drop ≤20% | Occlusion robustness |
| RandomShear | magnitude 0.1 | Deformation robustness |

**Policy P1 (conservative):** Scale + Translation + Jitter + Z-rotation. Preserves the approximate upright orientation of objects while introducing mild geometric variation.

**Policy P2 (aggressive):** Full SO(3) rotation + Subsampling + Point dropout + Jitter + Scale. Enforces strong invariances including arbitrary 3D orientation.

### 4.4 Downstream Evaluation Protocols

**Linear probe.** We freeze the pretrained encoder and train a single linear layer (1024 → 40) on top using SGD with lr=30.0, momentum=0.9, and cosine annealing for 100 epochs. This evaluates the quality of the frozen representations.

**Fine-tuning.** We initialize from pretrained weights and train the full encoder + linear head end-to-end using Adam with lr=0.001, weight_decay=1e-4 for 200 epochs. This measures the quality of pretrained features as initialization.

**Retrieval.** We extract L2-normalized features for all train and test samples and compute k-NN accuracy (k=1, 5, 20), Recall@K (K=1, 5, 10), and mean Average Precision (mAP) using cosine similarity.

**Robustness.** We evaluate on test-time corruptions at increasing severity: Gaussian noise (σ ∈ {0.01, 0.02, 0.05, 0.1}), point dropout (ratio ∈ {0.1, 0.3, 0.5}), z-axis rotation (∈ {15°, 30°, 45°, 90°, 180°}), and SO(3) rotation.

### 4.5 Training Details

| Hyperparameter | Value |
|---|---|
| Optimizer (pretrain) | SGD, momentum=0.9, weight_decay=1e-4 |
| Learning rate (pretrain) | 0.03, 10-epoch linear warmup + cosine decay |
| Pretrain epochs | 200 |
| Batch size | Auto (32 MPS / 64 CUDA / 16 CPU) |
| Queue size | 4,096 |
| Momentum coefficient | 0.999 |
| Temperature τ | 0.07 |
| Feature dim | 1,024 |
| Projection dim | 128 |
| Seed | 42 (deterministic mode) |

All experiments use PyTorch with cross-platform device selection (CUDA > MPS > CPU). Checkpoints save full model, optimizer, queue, and RNG state for exact reproducibility.

### 4.6 Challenges Encountered

<!--
TODO: Update this section with actual problems encountered during training.
Below are anticipated issues — revise based on what actually happened.
-->

**MPS backend limitations.** Apple Silicon's MPS backend does not support all PyTorch operations. We implemented a `mps_fallback()` context manager that gracefully redirects unsupported operations to CPU.

**Small dataset and queue recycling.** ModelNet40 has only ~9,800 training samples. With a queue size of 4,096 and batch size of 32, the queue is fully refreshed every ~2.5 epochs, meaning negatives are relatively fresh. However, this is still a concern compared to ImageNet-scale training where each negative is essentially unique.

**Class imbalance at low label fractions.** At 1% labels (~98 total samples for 40 classes), some classes have only 2 samples. Our stratified `LabelFractionSampler` guarantees at least 1 sample per class, but variance at this regime is inherently high.

---

## 5. Experiments and Results

### 5.1 Label Efficiency

Our primary experiment measures classification accuracy as a function of available labels, comparing SSL-pretrained encoders against randomly initialized baselines.

**Table 1: Classification accuracy (%) vs. label fraction — PointNet encoder.**

| Method | 1% | 5% | 10% | 20% | 50% | 100% |
|---|---|---|---|---|---|---|
| Random init → Linear probe | | | | | | |
| MoCo v2 → Linear probe | | | | | | |
| Random init → Fine-tune | | | | | | |
| MoCo v2 → Fine-tune | | | | | | |

<!-- TODO: Fill in results. Report mean ± std across 3 seeds. -->

<!--
**Figure: Label Efficiency Curve**
TODO: Plot accuracy (y-axis) vs. label fraction (x-axis, log scale) for all four rows above.
Include error bars (±1 std). This is the most important figure in the paper.
-->

### 5.2 Augmentation Ablation

We systematically evaluate 21 augmentation configurations with 50 pretrain epochs each, measuring linear probe accuracy at 5% and 10% label fractions, plus k-NN retrieval accuracy.

**Table 2: Augmentation ablation results.**

| Configuration | LP@5% | LP@10% | 1-NN |
|---|---|---|---|
| **Single augmentations** | | | |
| None (identity) | | | |
| Jitter only (σ=0.01) | | | |
| Scale only (0.8–1.2) | | | |
| Translation only (0.1) | | | |
| Z-rotation only (±15°) | | | |
| SO(3) rotation only (±180°) | | | |
| Point dropout only (≤20%) | | | |
| Subsample only (80%) | | | |
| Shear only (0.1) | | | |
| Patch dropout only | | | |
| **Combinations** | | | |
| Scale + Jitter | | | |
| Scale + Jitter + Translation | | | |
| P1 (conservative) | | | |
| P2 (aggressive) | | | |
| **Magnitude variations** | | | |
| Jitter low (σ=0.005) | | | |
| Jitter high (σ=0.05) | | | |
| Scale narrow (0.9–1.1) | | | |
| Scale wide (0.6–1.4) | | | |
| Z-rotation small (±5°) | | | |
| Z-rotation large (±45°) | | | |

<!-- TODO: Fill in results from ablation runs. -->

<!--
**Figure: Augmentation Ablation Bar Chart**
TODO: Horizontal bar chart sorted by LP@10% accuracy. Group by category (single/combo/magnitude).
-->

### 5.3 Retrieval Quality

We evaluate the structure of the learned embedding space using k-NN classification and information retrieval metrics.

**Table 3: Retrieval evaluation.**

| Method | 1-NN | 5-NN | 20-NN | R@1 | R@5 | R@10 | mAP |
|---|---|---|---|---|---|---|---|
| Random init | | | | | | | |
| MoCo v2 pretrained | | | | | | | |

<!-- TODO: Fill in results. -->

<!--
**Figure: Retrieval Examples**
TODO: Show 5 query shapes with their top-5 nearest neighbors from the test set.
Color-code correct (green) vs. incorrect (red) retrievals.
-->

### 5.4 Robustness to Corruptions

We test whether SSL pretraining improves robustness to test-time corruptions that the model was not explicitly trained on.

**Table 4: Robustness evaluation (linear probe accuracy %).**

| Corruption | Severity | Random Init | MoCo v2 |
|---|---|---|---|
| Clean | — | | |
| Gaussian noise | σ=0.01 | | |
| Gaussian noise | σ=0.02 | | |
| Gaussian noise | σ=0.05 | | |
| Gaussian noise | σ=0.1 | | |
| Point dropout | 10% | | |
| Point dropout | 30% | | |
| Point dropout | 50% | | |
| Z-rotation | 15° | | |
| Z-rotation | 45° | | |
| Z-rotation | 90° | | |
| Z-rotation | 180° | | |
| SO(3) rotation | 15° | | |
| SO(3) rotation | 45° | | |
| SO(3) rotation | 90° | | |
| SO(3) rotation | 180° | | |

<!-- TODO: Fill in results. -->

<!--
**Figure: Robustness Curves**
TODO: Line plots of accuracy vs. severity for each corruption type.
Two lines per plot: random init vs. MoCo v2.
-->

### 5.5 Encoder Comparison

We compare PointNet and the Set Transformer encoder using identical pretraining and evaluation protocols.

**Table 5: PointNet vs. Set Transformer.**

| Encoder | Params | LP@10% | LP@100% | FT@100% | 1-NN |
|---|---|---|---|---|---|
| PointNet | | | | | |
| Set Transformer | | | | | |

<!-- TODO: Fill in results. -->

### 5.6 Qualitative Analysis

<!--
**Figure: t-SNE / UMAP Embedding Visualization**
TODO: Two side-by-side 2D scatter plots of test set embeddings colored by class.
Left: random initialization. Right: MoCo v2 pretrained.
Expect tighter per-class clusters in the pretrained version.
-->

<!--
**Figure: Training Curves**
TODO: (a) Pretraining loss over 200 epochs. (b) Linear probe accuracy over 100 epochs.
Show convergence behavior.
-->

---

## 6. Analysis and Discussion

### 6.1 Deep Learning Design Choices

**Problem structure and model structure.** 3D point clouds are unordered sets of $(x, y, z)$ coordinates. This fundamental property drives our architectural decisions. PointNet achieves permutation invariance via symmetric aggregation (global max-pooling): regardless of how the $N$ input points are ordered, the max over each feature dimension yields the same result. The Set Transformer achieves permutation equivariance through self-attention (which computes pairwise interactions without positional bias) and aggregates via a learned [CLS] token. Neither architecture uses positional encoding, which would break the set-input assumption.

**Learned vs. non-learned components.** Our system has a clear separation between learned and fixed components:

- *Learned:* Encoder weights (shared MLPs or attention parameters), projection head weights, linear classifier weights. These are updated via backpropagation.
- *Non-learned (but adaptive):* The momentum encoder parameters, which are a lagged copy of the query encoder updated via EMA. These are never directly optimized.
- *Non-learned (fixed):* Augmentation transforms (stochastic but parameter-free at inference), global max-pooling, unit-sphere normalization, L2 normalization of embeddings.

**Input and output representations.** The input to the encoder is a tensor of shape $(B, 1024, 3)$: a batch of $B$ point clouds, each containing 1,024 points with 3 Cartesian coordinates. Preprocessing normalizes each cloud to the unit sphere (center at centroid, scale so the farthest point has distance 1). The encoder output is a $(B, 1024)$ feature vector. The projection head maps this to $(B, 128)$ L2-normalized embeddings for contrastive learning. For downstream classification, a linear layer maps $(B, 1024)$ features to $(B, 40)$ logits over ModelNet40 categories.

**Loss functions.** During pretraining, InfoNCE loss formulates contrastive learning as a $(K+1)$-way classification problem: given the query, identify the positive key among $K = 4{,}096$ negatives. The temperature $\tau = 0.07$ sharpens the softmax distribution, encouraging the model to make fine-grained distinctions. For downstream classification, we use standard cross-entropy loss over 40 classes.

**Overfitting and generalization.** SSL pretraining is inherently regularizing: the task is defined by stochastic augmentations, creating effectively infinite training pairs from finite data. This is particularly valuable in the low-label regime. With only 1% of labels (98 samples for 40 classes), a randomly initialized network will overfit severely, while a pretrained encoder provides a strong feature space that constrains the downstream classifier. We quantify this by reporting test accuracy across multiple seeds and label fractions.

**Hyperparameters and optimization.** We use SGD for pretraining (standard for contrastive learning; Adam can destabilize MoCo's momentum mechanism). A 10-epoch linear warmup prevents large early gradients from corrupting the momentum encoder's initial EMA. Cosine annealing provides smooth learning rate decay. For downstream fine-tuning, we switch to Adam with a smaller learning rate (0.001), which is standard for transfer learning. Key contrastive hyperparameters ($\tau = 0.07$, $m = 0.999$, $K = 4{,}096$) follow the values established by He et al. [3].

**Framework and existing code.** All code is implemented in PyTorch with explicit training loops (no PyTorch Lightning or other abstractions). Logging uses TensorBoard with optional Weights & Biases integration. The PointNet architecture follows Qi et al. [1] and the MoCo v2 framework follows He et al. [3, 4]. No pretrained weights are used—all encoders are trained from scratch.

### 6.2 Discussion

<!--
TODO: Fill in this section based on actual results. Address:
- Did SSL pretraining meet the success criteria? (≥80% of supervised accuracy at 10% labels)
- Which augmentations mattered most? Any surprises?
- How did the momentum queue interact with the small dataset?
- PointNet vs. Transformer: which was better and why?
- Robustness: did SSL help, and for which corruption types?
- Limitations of the study (dataset size, single benchmark, etc.)
-->

---

## 7. Conclusion

<!--
TODO: Write once results are available. Template:

We studied self-supervised contrastive pretraining for 3D point cloud classification using
MoCo v2 with PointNet and Set Transformer encoders. Our key findings are:

1. [Label efficiency result]: MoCo v2 pretraining achieves X% of fully supervised accuracy
   using only Y% of labels, compared to Z% for random initialization.
2. [Augmentation finding]: [Which augmentation or policy worked best] proved most critical
   for contrastive learning on point clouds.
3. [Robustness/retrieval finding]: SSL-pretrained features show [improved/comparable]
   robustness to [corruptions] and [better/comparable] retrieval structure.

These results suggest that self-supervised pretraining is a practical strategy for reducing
labeling costs in 3D perception tasks, particularly when [specific condition from results].

**Limitations.** Our study is limited to a single benchmark (ModelNet40) with synthetic CAD
models. Validating on real-world scanned data (ScanObjectNN) and scaling to larger datasets
remain important directions for future work.
-->

---

## References

[1] C. R. Qi, H. Su, K. Mo, and L. J. Guibas. PointNet: Deep learning on point sets for 3D classification and segmentation. In *CVPR*, 2017.

[2] C. R. Qi, L. Yi, H. Su, and L. J. Guibas. PointNet++: Deep hierarchical feature learning on point sets in a metric space. In *NeurIPS*, 2017.

[3] K. He, H. Fan, Y. Wu, S. Xie, and R. Girshick. Momentum contrast for unsupervised visual representation learning. In *CVPR*, 2020.

[4] X. Chen, H. Fan, R. Girshick, and K. He. Improved baselines with momentum contrastive learning. *arXiv:2003.04297*, 2020.

[5] T. Chen, S. Kornblith, M. Norouzi, and G. Hinton. A simple framework for contrastive learning of visual representations. In *ICML*, 2020.

[6] Z. Wu, S. Song, A. Khosla, F. Yu, L. Zhang, X. Tang, and J. Xiao. 3D ShapeNets: A deep representation for volumetric shapes. In *CVPR*, 2015.

[7] Y. Wang, Y. Sun, Z. Liu, S. E. Sarma, M. M. Bronstein, and J. M. Solomon. Dynamic graph CNN for learning on point clouds. *ACM TOG*, 2019.

[8] H. Zhao, L. Jiang, J. Jia, P. Torr, and V. Koltun. Point Transformer. In *ICCV*, 2021.

[9] S. Xie, J. Gu, D. Guo, C. R. Qi, L. Guibas, and O. Litany. PointContrast: Unsupervised pre-training for 3D point cloud understanding. In *ECCV*, 2020.

[10] M. Afham, I. Dissanayake, D. Kumara, D. Thilakarathna, and R. Rodrigo. CrossPoint: Self-supervised cross-modal contrastive learning for 3D point cloud understanding. In *CVPR*, 2022.

[11] Y. Pang, W. Wang, F. E. Tay, W. Liu, Y. Tian, and L. Yuan. Masked autoencoders for point cloud self-supervised learning. In *ECCV*, 2022.

[12] J.-B. Grill et al. Bootstrap your own latent: A new approach to self-supervised learning. In *NeurIPS*, 2020.

[13] X. Chen and K. He. Exploring simple Siamese representation learning. In *CVPR*, 2021.

[14] T. Gebru et al. Datasheets for Datasets. *Communications of the ACM*, 2021.

---

## Appendix: Team Contributions

| Member | Contributions |
|---|---|
| [Your Name] | Solo project: full implementation (data pipeline, encoders, MoCo v2, evaluation suite, augmentation ablation framework), all experiments, analysis, and report writing |
