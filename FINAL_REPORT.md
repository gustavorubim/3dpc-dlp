# Self-Supervised Contrastive Pretraining on 3D Point Clouds for Label-Efficient Classification

**CS 7643 Deep Learning — Final Report**

**[Your Name Here]**

---

## Abstract

We investigate whether self-supervised contrastive pretraining can reduce the labeled data requirements for 3D point cloud classification. We adapt Momentum Contrast v2 (MoCo v2) to operate directly on raw point clouds, using PointNet and a lightweight Set Transformer as encoders. Our approach pretrains on the full ModelNet40 training set without labels, then evaluates downstream classification accuracy when only 1–100% of labels are available. We conduct a systematic ablation over 20 augmentation configurations to determine which 3D geometric transforms drive contrastive learning performance. We further evaluate representation quality through nearest-neighbor retrieval and robustness to test-time corruptions including noise, point dropout, and arbitrary rotations.

Our pretrained PointNet achieves 71.0% linear probe accuracy with only 10% of labels, compared to 59.6% for a randomly initialized baseline—an 11.4 percentage point improvement. With fine-tuning, the pretrained model reaches 88.3% accuracy at full labels. The SSL-pretrained encoder also yields strong retrieval performance (82.2% 1-NN accuracy, 95.2% Recall@10) and maintains robustness to point dropout (83.3% mean accuracy vs. 83.8% clean).

---

## 1. Introduction

Classifying 3D objects from point clouds is important for robotics, autonomous driving, and augmented reality. Modern deep learning approaches achieve strong accuracy on benchmarks like ModelNet40, but they require thousands of labeled examples per category. Labeling 3D shapes is expensive: unlike 2D images where crowdworkers can quickly tag photos, 3D annotation requires spatial reasoning, specialized tools, and sometimes domain expertise. In practice, unlabeled 3D data is far more abundant than labeled data—LiDAR sensors, depth cameras, and CAD repositories generate massive volumes of unannotated point clouds.

Self-supervised learning (SSL) offers a path forward: train a neural network to learn useful representations from unlabeled data, then transfer those representations to downstream tasks where labels are scarce. This paradigm has been transformative in 2D computer vision, where methods like MoCo v2 [3, 4] and SimCLR [5] learn representations that rival supervised pretraining. However, adapting these methods to 3D point clouds raises open questions. Point clouds are unordered sets of coordinates—fundamentally different from pixel grids—and require different augmentation strategies, architectures, and design considerations.

In this work, we apply MoCo v2 to raw 3D point clouds and conduct a systematic study of the factors that determine SSL effectiveness in this domain. We focus on three questions:

1. **Label efficiency:** How much does SSL pretraining reduce the number of labels needed for competitive classification accuracy?
2. **Augmentation design:** Which 3D geometric transformations matter most for contrastive learning, and how sensitive is performance to augmentation strength?
3. **Representation quality:** Do SSL-pretrained features yield better retrieval structure and robustness than features trained from scratch?

Our contributions are: (i) an adaptation of MoCo v2 to raw point clouds that works at batch sizes of 32–64, making it accessible on consumer hardware including Apple Silicon; (ii) a comprehensive augmentation ablation across 20 configurations; and (iii) a multi-faceted evaluation covering label efficiency, retrieval quality, and corruption robustness.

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
| Categories | 40 (airplane, chair, table, ...) |
| Points per shape | 2,048 (subsampled to 1,024) |
| Coordinates | XYZ only (no normals) |
| Normalization | Unit-sphere (centroid-centered, max radius = 1) |
| Class balance | Imbalanced (64–889 samples per class) |

The dataset exhibits significant class imbalance, as shown in Figure 1. The largest class (dresser) contains 889 training samples while the smallest (xbox) has only 64—a 14:1 ratio. This imbalance is particularly relevant for low-label experiments, where minority classes may have very few labeled examples.

![Class Distribution](figures/class_distribution.png)
*Figure 1: ModelNet40 class distribution across train and test splits, sorted by training set frequency. The dataset is notably imbalanced, with a 14:1 ratio between the largest and smallest classes.*

Figure 2 shows example point clouds from five representative categories, illustrating the diversity of geometric structures in the dataset.

![Example Point Clouds](figures/example_point_clouds.png)
*Figure 2: Example point clouds from ModelNet40 (1,024 points each). From left to right: airplane, chair, toilet, guitar, sofa. Each shape is unit-sphere normalized.*

For low-label evaluation, we subsample the training set at fractions of 1%, 5%, 10%, 20%, 50%, and 100%. A stratified sampler ensures balanced class representation at each fraction, guaranteeing at least one sample per class. All experiments at each fraction are repeated across 3 random seeds with results reported as mean +/- standard deviation.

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
| Random init → Linear probe | 33.1 ± 0.5 | 51.0 ± 1.6 | 59.6 ± 0.5 | 67.0 ± 0.9 | 74.4 ± 0.3 | 77.6 ± 0.3 |
| MoCo v2 → Linear probe | 44.7 ± 1.4 | 62.1 ± 2.2 | 71.0 ± 1.3 | 77.4 ± 1.2 | 81.5 ± 0.3 | 83.5 ± 0.1 |
| MoCo v2 → Fine-tune | 52.0 ± 1.3 | 73.1 ± 0.6 | 78.5 ± 0.1 | 82.5 ± 0.5 | 86.1 ± 0.6 | 88.3 ± 0.1 |

SSL pretraining provides consistent improvements at all label fractions. The advantage is most pronounced in the low-label regime: at 1% labels, MoCo v2 linear probe achieves 44.7% vs. 33.1% for random init (+11.6 pp). Even at 100% labels, pretraining adds +5.9 pp for linear probe and the fine-tuned model reaches 88.3%.

![Label Efficiency](figures/label_efficiency.png)
*Figure 3: Label efficiency curves comparing MoCo v2 pretrained models against random initialization. Error bars show ±1 standard deviation across 3 seeds. SSL pretraining yields the largest gains at low label fractions (1–10%).*

![SSL Improvement](figures/ssl_improvement.png)
*Figure 4: Absolute accuracy improvement (percentage points) of MoCo v2 linear probe over random initialization at each label fraction. The benefit of SSL pretraining is largest in the low-data regime and diminishes as more labels become available.*

### 5.2 Augmentation Ablation

We systematically evaluate 20 augmentation configurations with 50 pretrain epochs each, measuring linear probe accuracy at 5% and 10% label fractions, plus k-NN retrieval accuracy.

**Table 2: Augmentation ablation results.**

| Configuration | LP@5% | LP@10% | 1-NN |
|---|---|---|---|
| **Single augmentations** | | | |
| None (identity) | 48.8 | 65.4 | 80.6 |
| Jitter only (σ=0.01) | 49.7 | 66.5 | 81.0 |
| Scale only (0.8–1.2) | 51.2 | 66.2 | 81.0 |
| Translation only (0.1) | 46.8 | 64.8 | 81.1 |
| Z-rotation only (±15°) | 50.9 | 66.2 | 80.7 |
| SO(3) rotation only (±180°) | 51.9 | 64.1 | 81.3 |
| Point dropout only (≤20%) | 54.7 | 64.4 | 80.8 |
| Subsample only (80%) | 57.1 | 66.5 | 80.8 |
| Shear only (0.1) | 51.0 | 66.2 | 81.9 |
| Patch dropout only | 52.0 | 66.4 | 81.4 |
| **Combinations** | | | |
| Scale + Jitter | 52.9 | 67.0 | 81.8 |
| Scale + Jitter + Translation | 46.2 | 65.7 | 81.5 |
| P1 (conservative) | 48.9 | 66.8 | 81.9 |
| P2 (aggressive) | 49.7 | 65.9 | 82.7 |
| **Magnitude variations** | | | |
| Jitter low (σ=0.005) | 49.2 | 66.7 | 80.9 |
| Jitter high (σ=0.05) | 53.7 | 67.3 | 82.0 |
| Scale narrow (0.9–1.1) | 45.4 | 65.2 | 80.6 |
| Scale wide (0.6–1.4) | 50.9 | 65.0 | 80.9 |
| Z-rotation small (±5°) | 47.8 | 66.2 | 80.6 |
| Z-rotation large (±45°) | 52.7 | 66.9 | 80.9 |

![Augmentation Ablation](figures/augmentation_ablation.png)
*Figure 5: Augmentation ablation results sorted by linear probe accuracy at 10% labels. Colors indicate category: single augmentations (green), combinations (blue), and magnitude variations (orange).*

Key findings from the ablation:

- **Jitter high (σ=0.05)** and **Scale + Jitter** achieve the best LP@10% (67.3% and 67.0%), suggesting that moderate noise combined with geometric variation produces the most discriminative features at 50 pretrain epochs.
- **Subsample** stands out as the strongest single augmentation at LP@5% (57.1%), indicating that learning density invariance is particularly valuable when very few labels are available.
- **P2 (aggressive)** achieves the best 1-NN retrieval (82.7%), suggesting that stronger augmentations produce more structured embedding spaces even if they slightly reduce linear probe performance.
- **Translation alone** consistently underperforms, likely because the unit-sphere normalization already centers point clouds, making translation a weak augmentation signal.

### 5.3 Retrieval Quality

We evaluate the structure of the learned embedding space using k-NN classification and information retrieval metrics.

**Table 3: Retrieval evaluation (MoCo v2 pretrained, 200 epochs).**

| Metric | Value |
|---|---|
| 1-NN accuracy | 82.2% |
| 5-NN accuracy | 81.4% |
| 20-NN accuracy | 79.4% |
| Recall@1 | 82.2% |
| Recall@5 | 93.2% |
| Recall@10 | 95.2% |
| mAP | 41.2% |

The pretrained encoder produces an embedding space with strong local structure: 1-NN accuracy (82.2%) nearly matches the linear probe at 100% labels (83.5%), indicating that the learned features form well-separated class clusters without any supervised training. Recall@10 of 95.2% means that for the vast majority of queries, a correct match appears within the top 10 nearest neighbors. The mAP of 41.2% reflects the challenge of ranking across 40 fine-grained classes with highly variable inter-class similarity.

### 5.4 Robustness to Corruptions

We test whether SSL pretraining improves robustness to test-time corruptions that the model was not explicitly trained on.

**Table 4: Robustness evaluation (MoCo v2 linear probe accuracy %).**

| Corruption | Severity | Accuracy |
|---|---|---|
| Clean | — | 83.8 |
| Gaussian noise | σ=0.01 | 83.0 |
| Gaussian noise | σ=0.02 | 83.0 |
| Gaussian noise | σ=0.05 | 73.5 |
| Gaussian noise | σ=0.1 | 39.5 |
| Point dropout | 10% | 83.5 |
| Point dropout | 30% | 83.9 |
| Point dropout | 50% | 82.4 |
| Z-rotation | 15° | 82.1 |
| Z-rotation | 30° | 69.6 |
| Z-rotation | 45° | 54.1 |
| Z-rotation | 90° | 32.8 |
| Z-rotation | 180° | 23.5 |
| SO(3) rotation | 15° | 80.5 |
| SO(3) rotation | 30° | 67.1 |
| SO(3) rotation | 45° | 52.9 |
| SO(3) rotation | 90° | 30.6 |
| SO(3) rotation | 180° | 17.9 |

![Robustness](figures/robustness.png)
*Figure 6: Robustness to test-time corruptions at increasing severity levels. The model is highly robust to point dropout (mean drop: 0.5 pp) and mild noise, but degrades significantly under large rotations, as expected from pretraining with Policy P1 (conservative, z-rotation ±15° only).*

The SSL-pretrained model shows strong robustness to **point dropout** (mean accuracy 83.3%, only 0.5 pp below clean) and **mild Gaussian noise** (83.0% at σ=0.01–0.02). Performance degrades gracefully with noise up to σ=0.05 (73.5%) but drops sharply at σ=0.1 (39.5%). **Rotation** is the primary weakness: accuracy degrades from 82.1% at 15° z-rotation to 23.5% at 180°. This is expected since the default pretraining used Policy P1, which only applies ±15° z-rotations—the model has not learned rotation invariance beyond this range.

### 5.5 Encoder Comparison

The Set Transformer encoder was not evaluated in this run. Only the PointNet encoder was used for all experiments reported above.

### 5.6 Qualitative Analysis

The retrieval evaluation provides qualitative insight into the learned embedding space. Of 5 sampled queries, 3 returned all 5 correct nearest neighbors (classes 21, 22, 23), 1 returned 2/5 correct (class 10), and 1 returned 0/5 correct (class 37). The failures occurred for visually similar classes (e.g., vase confused with lamp and dresser), suggesting the embedding space captures geometric similarity but struggles with fine-grained distinctions between structurally similar categories.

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

**SSL pretraining meets the success criteria.** The pretrained linear probe achieves 71.0% accuracy at 10% labels, which is 91.4% of the random-init baseline's full-supervision accuracy (77.6%). This exceeds the 80% threshold set as the project's success criterion. The improvement is consistent across all label fractions, with the largest gains in the 1–10% range (+11.1 to +11.6 pp).

**Augmentation findings.** The ablation reveals that no single augmentation dominates; rather, the best results come from moderate-strength augmentations or simple combinations. Subsample (which forces the model to recognize objects from partial observations) and higher-magnitude jitter (which teaches noise robustness) are the strongest individual transforms. Adding translation to combinations can actually hurt (Scale+Jitter+Translation underperforms Scale+Jitter), likely because unit-sphere normalization already removes positional information. P2 (aggressive) produces the best retrieval structure (82.7% 1-NN) but slightly lower linear probe scores than simpler configurations, suggesting that very strong augmentations may sacrifice some discriminative power for a more uniformly structured embedding space.

**Robustness profile.** The model is highly robust to point dropout—accuracy barely changes even when 50% of points are removed (82.4% vs. 83.8% clean). This suggests that PointNet's global max-pooling naturally provides density invariance, as the maximum feature values persist even with substantial point removal. Rotation is the clear weakness, which directly follows from the pretraining augmentation policy (P1 uses only ±15° z-rotation). Pretraining with P2 (which includes SO(3) rotations) would likely improve rotation robustness at the cost of canonical-pose accuracy.

**Limitations.** This study uses a single benchmark (ModelNet40) with synthetic CAD models that are clean and complete. Real-world point clouds from LiDAR or depth sensors are noisy, partial, and variable-density. The dataset is also relatively small (~10K samples), limiting the diversity of negatives in the MoCo queue. The Set Transformer encoder was not evaluated in this experimental run, so we cannot draw conclusions about the relative merit of attention-based architectures for this task.

---

## 7. Conclusion

We studied self-supervised contrastive pretraining for 3D point cloud classification using MoCo v2 with a PointNet encoder. Our key findings are:

1. **Label efficiency:** MoCo v2 pretraining achieves 71.0% linear probe accuracy using only 10% of labels, compared to 59.6% for random initialization—an 11.4 pp improvement. With fine-tuning, the pretrained model reaches 88.3% at full labels.
2. **Augmentation design:** Moderate-strength augmentations (jitter σ=0.05, subsample to 80%) and simple combinations (scale + jitter) outperform both no augmentation and aggressive multi-augmentation policies for linear probe evaluation. Stronger policies (P2) produce better embedding structure as measured by k-NN retrieval.
3. **Robustness and retrieval:** The SSL-pretrained encoder achieves 82.2% 1-NN retrieval accuracy and 95.2% Recall@10, demonstrating well-structured embeddings. The model is highly robust to point dropout (0.5 pp mean accuracy drop) but vulnerable to rotations beyond the pretraining augmentation range.

These results confirm that self-supervised pretraining is a practical strategy for reducing labeling costs in 3D point cloud classification, particularly in the low-label regime (1–10% of labels) where the improvement over random initialization is most substantial.

**Limitations.** Our study is limited to a single benchmark (ModelNet40) with synthetic CAD models. Validating on real-world scanned data (ScanObjectNN) and scaling to larger datasets remain important directions for future work. Additionally, the Set Transformer encoder was not evaluated in this run, and longer pretraining or larger queue sizes may further improve performance.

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
