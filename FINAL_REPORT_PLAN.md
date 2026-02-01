# Final Report Plan: PC3D-SSL

**CS 7643 Deep Learning — Final Report Outline & Checklist**

This document maps every rubric item (60 points total) to specific sections of a 4–6 page CVPR-style paper and provides guidance on what to include.

---

## Paper Structure Overview

| Section | Pages | Rubric Items Covered |
|---|---|---|
| 1. Introduction | 0.5–0.75 | Problem statement (5), motivation/impact (5) |
| 2. Related Work | 0.5–0.75 | Current approaches & limits (5) |
| 3. Dataset | 0.25–0.5 | Data description (5) |
| 4. Approach | 1.0–1.5 | Method details (10), challenges (5) |
| 5. Experiments & Results | 1.0–1.5 | Metrics & results (10), figures/tables (5) |
| 6. Analysis & Discussion | 0.5–0.75 | DL concepts (5), clarity (5) |
| 7. Conclusion | 0.25 | — |
| References | no limit | Required |
| Appendix: Contributions | no limit | Required |

---

## Section-by-Section Guide

### 1. Introduction (5 + 5 = 10 pts)

**Rubric: "What did you try to do?" (5 pts)**
- Open with the problem in plain language: labeling 3D shapes is expensive; can we learn good representations without labels?
- State the approach in one sentence: self-supervised contrastive pretraining using MoCo v2 on raw 3D point clouds.
- State the key finding: e.g., "With only 10% of labels, our pretrained PointNet matches X% of fully supervised accuracy."

**Rubric: "Who cares? What difference will it make?" (5 pts)**
- Paragraph on practical impact: reduced labeling cost for robotics, autonomous driving, medical imaging.
- Paragraph on scientific contribution: systematic augmentation ablation, hardware-efficient SSL, bridging 2D SSL to 3D.

**Guidance:**
- Do NOT use jargon without defining it first.
- Include a teaser figure (architecture overview or key result plot) to orient the reader.

---

### 2. Related Work (5 pts)

**Rubric: "How is it done today? Limits of current practice?" (5 pts)**

Cover three areas, ~1 paragraph each:

1. **Supervised 3D classification:** PointNet, PointNet++, DGCNN, Point Transformer. Limitation: require full labels.
2. **Self-supervised learning (2D):** SimCLR, MoCo, BYOL. Limitation: designed for images, large compute requirements.
3. **SSL for 3D:** PointContrast, CrossPoint, Point-MAE. Limitation: scene-level focus, multi-modal dependencies, less systematic augmentation study.

**Guidance:**
- Explicitly state the gap your work fills at the end of this section.
- Cite all methods mentioned. Use the 14 references from the proposal.

---

### 3. Dataset (5 pts)

**Rubric: "What data did you use?" (5 pts)**

Include a concise Datasheets-style description:

- Source, size, splits (9,843 train / 2,468 test)
- 40 categories, class imbalance statistics
- Preprocessing: 2048 → 1024 points, unit-sphere normalization
- XYZ coordinates only (no normals)
- Label fraction protocol: 1%, 5%, 10%, 20%, 50%, 100% with stratified sampling
- 3 seeds per fraction for error bars

**Guidance:**
- A small table works well here (3-4 rows).
- Mention the download/caching mechanism briefly if space allows.

---

### 4. Approach (10 + 5 = 15 pts)

**Rubric: "What did you do exactly? How? Why? Anything new?" (10 pts)**

**4.1 MoCo v2 Framework**
- Diagram of the full pipeline (Figure 1): query encoder, momentum encoder, projection heads, queue.
- Mathematical formulation of InfoNCE loss.
- Key hyperparameters in a table: τ=0.07, m=0.999, queue=4096, lr=0.03, epochs=200.
- Why MoCo v2 over SimCLR: works at batch 32-64, decouples batch size from negatives.

**4.2 Encoder Architectures**
- PointNet: shared MLPs + global max-pool. Permutation invariant by design.
- Set Transformer: self-attention + [CLS] token. No positional encoding.
- Table comparing parameter counts and FLOPs.

**4.3 Projection Head**
- 2-layer MLP (1024→1024→128) with BatchNorm, ReLU, L2 normalization.
- Discarded after pretraining.

**4.4 Augmentation Strategies**
- Table of all augmentations with parameters.
- P1 (conservative) and P2 (aggressive) policy descriptions.
- Visual examples of augmented point clouds (Figure 2).

**4.5 Downstream Evaluation Protocols**
- Linear probe: frozen encoder, SGD lr=30, 100 epochs.
- Fine-tuning: unfrozen, Adam lr=0.001, 200 epochs.
- Retrieval: k-NN in embedding space.
- Robustness: test-time corruptions.

**Rubric: "Problems anticipated? Problems encountered?" (5 pts)**

Dedicate a paragraph or subsection to:
- Augmentation collapse risk and how ablation addresses it.
- MPS compatibility issues and fallback strategy.
- Small dataset challenges (queue recycling, class imbalance at low fractions).
- Any surprising findings during implementation.

**Guidance:**
- This is the longest section. Use figures and tables to save space.
- The "anything new" component should be clearly stated: systematic augmentation ablation + hardware-efficient design.

---

### 5. Experiments & Results (10 + 5 = 15 pts)

**Rubric: "How did you measure success? Quantitative + qualitative results?" (10 pts)**

**5.1 Main Results**

*Table 1: Classification Accuracy vs. Label Fraction*

| Method | 1% | 5% | 10% | 20% | 50% | 100% |
|---|---|---|---|---|---|---|
| Random init (linear probe) | — | — | — | — | — | — |
| MoCo v2 (linear probe) | — | — | — | — | — | — |
| Random init (fine-tune) | — | — | — | — | — | — |
| MoCo v2 (fine-tune) | — | — | — | — | — | — |

*Figure 3: Label Efficiency Curve* — Accuracy vs. label fraction with error bars.

**5.2 Augmentation Ablation**

*Table 2: Augmentation Ablation Results*
- All 21 experiments: single augs, combinations, policies, magnitude variations.
- Metrics: linear probe accuracy (10% labels), k-NN accuracy.

*Figure 4: Augmentation Ablation Bar Chart*

Key insights to discuss:
- Which individual augmentation matters most?
- Does combination outperform singles?
- P1 vs. P2: which policy wins and why?
- Magnitude sensitivity analysis.

**5.3 Retrieval Quality**

*Table 3: Retrieval Metrics*

| Method | 1-NN | 5-NN | 20-NN | R@1 | R@5 | R@10 | mAP |
|---|---|---|---|---|---|---|---|
| Random init | — | — | — | — | — | — | — |
| MoCo v2 | — | — | — | — | — | — | — |

*Figure 5: Retrieval Examples* — 5 query shapes with top-5 neighbors.

**5.4 Robustness**

*Table 4: Robustness to Corruptions*

| Corruption | Clean | Low | Med | High | Relative Drop |
|---|---|---|---|---|---|
| Gaussian noise | — | — | — | — | — |
| Point dropout | — | — | — | — | — |
| Z-rotation | — | — | — | — | — |
| SO(3) rotation | — | — | — | — | — |

*Figure 6: Robustness Curves* — Accuracy vs. corruption severity.

**5.5 Encoder Comparison**

*Table 5: PointNet vs. Set Transformer*

| Encoder | Params | LP@10% | LP@100% | FT@100% | k-NN |
|---|---|---|---|---|---|
| PointNet | — | — | — | — | — |
| Transformer | — | — | — | — | — |

**5.6 Qualitative Results**

*Figure 7: t-SNE / UMAP Embeddings* — Side-by-side: random init vs. pretrained, colored by class.

*Figure 8: Training Curves* — Pretraining loss, downstream accuracy over epochs.

**Rubric: "Figures / tables / visualizations" (5 pts)**

Required figures (8 total):
1. Architecture diagram (MoCo v2 pipeline)
2. Augmentation visualization (original + P1 + P2)
3. Label efficiency curve (accuracy vs. fraction)
4. Augmentation ablation bar chart
5. Retrieval examples (query + top-5 neighbors)
6. Robustness curves (accuracy vs. severity)
7. t-SNE / UMAP embedding visualization
8. Training curves (loss + accuracy)

Required tables (6 total):
1. Main results (accuracy vs. label fraction)
2. Augmentation ablation results
3. Retrieval metrics
4. Robustness summary
5. Encoder comparison
6. Hyperparameters

---

### 6. Analysis & Discussion (5 + 5 = 10 pts)

**Rubric: "Overall clarity, self-contained" (5 pts)**

Ensure the paper:
- Defines all notation and terminology on first use.
- Can be understood without reading referenced papers.
- Has consistent formatting, no orphan references, no undefined symbols.
- Flows logically: problem → method → experiments → insights.

**Rubric: "Understanding of DL concepts" (5 pts)**

Address each concept explicitly (can be woven throughout or in a dedicated subsection):

1. **Problem structure ↔ model structure:** Point clouds are unordered sets → permutation-invariant architectures (max-pool, self-attention without positional encoding).

2. **Learned vs. non-learned:** Encoder/projection weights (learned), momentum encoder (EMA, not directly learned), augmentations (fixed stochastic transforms), max-pooling (no parameters), L2 normalization (no parameters).

3. **Input/output representations:** Input (B, 1024, 3) XYZ coordinates → encoder output (B, 1024) features → projection (B, 128) for contrastive loss → downstream (B, 40) logits.

4. **Pre/post-processing:** Unit-sphere normalization (pre), L2 normalization of embeddings (post-projection), augmentations applied per-view.

5. **Loss function:** InfoNCE for pretraining (cross-entropy over similarity scores with temperature), cross-entropy for downstream classification.

6. **Overfitting / generalization:** SSL provides regularization via augmentation-defined task; low-label regime is high-risk for overfitting → pretrained features mitigate this; multiple seeds for statistical reliability.

7. **Hyperparameters & optimizer:** SGD for pretraining (stability with MoCo), Adam for fine-tuning; cosine LR schedule; temperature τ controls contrastive loss sharpness; momentum m controls encoder update speed.

8. **DL framework & existing code:** PyTorch, TensorBoard, custom training loops (no Lightning/Hydra). PointNet architecture adapted from Qi et al. MoCo v2 framework adapted from He et al. No pretrained weights used.

---

### 7. Conclusion (0 pts, but expected)

- Summarize key findings in 3-4 sentences.
- State the main takeaway: how much label reduction is achieved.
- Mention limitations and future work (e.g., larger datasets, scene-level SSL, multi-modal pretraining).

---

### References (required, no page limit)

- All 14+ papers cited in the proposal.
- Add any additional references discovered during experiments.
- Use consistent citation format (e.g., numbered or author-year).

---

### Appendix: Team Contributions (required, no page limit)

| Member | Contributions |
|---|---|
| [Your Name] | Solo project: all implementation, experiments, analysis, and writing |

---

## Complete Checklist

### Introduction / Background / Motivation (20 pts)

- [ ] (5 pts) Plain-language problem statement — no jargon, accessible to non-experts
- [ ] (5 pts) Background on current approaches — PointNet, PointNet++, DGCNN, SimCLR, MoCo, 3D SSL methods
- [ ] (5 pts) Limitations of current practice — label dependence, large batch requirements, augmentation gaps
- [ ] (5 pts) Motivation and impact — who benefits, what difference it makes
- [ ] (5 pts) Dataset description — ModelNet40 in Datasheets style with splits, preprocessing, label fractions

### Approach (15 pts)

- [ ] (10 pts) Method description — MoCo v2 framework, encoder architectures, projection head, augmentation strategies
- [ ] (—) Mathematical formulation — InfoNCE loss equation, momentum update equation
- [ ] (—) Architecture details — PointNet layers, transformer config, projection head dimensions
- [ ] (—) Augmentation table — all transforms with parameters
- [ ] (—) Hyperparameter table — all training settings
- [ ] (—) Novelty statement — what is new about this work
- [ ] (5 pts) Challenges — anticipated and encountered problems with solutions

### Experiments and Results (10 pts)

- [ ] (10 pts) Experimental setup — baselines, metrics, evaluation protocols
- [ ] (—) Main results table — accuracy vs. label fraction
- [ ] (—) Label efficiency curve — figure with error bars
- [ ] (—) Augmentation ablation — 21 experiments, table + bar chart
- [ ] (—) Retrieval metrics — k-NN, Recall@K, mAP
- [ ] (—) Robustness results — corruption types and severities
- [ ] (—) Encoder comparison — PointNet vs. Transformer
- [ ] (—) Qualitative results — t-SNE, retrieval examples

### Figures & Tables (5 pts)

- [ ] Figure 1: Architecture diagram (MoCo v2 pipeline)
- [ ] Figure 2: Augmentation visualization (original vs. P1 vs. P2)
- [ ] Figure 3: Label efficiency curve
- [ ] Figure 4: Augmentation ablation bar chart
- [ ] Figure 5: Retrieval examples
- [ ] Figure 6: Robustness curves
- [ ] Figure 7: t-SNE / UMAP embeddings
- [ ] Figure 8: Training curves

- [ ] Table 1: Main results (accuracy vs. label fraction)
- [ ] Table 2: Augmentation ablation
- [ ] Table 3: Retrieval metrics
- [ ] Table 4: Robustness summary
- [ ] Table 5: Encoder comparison
- [ ] Table 6: Hyperparameters

### Clarity & Self-Containedness (5 pts)

- [ ] All notation defined on first use
- [ ] Paper readable without external references
- [ ] Consistent formatting throughout
- [ ] Logical flow: problem → method → experiments → insights
- [ ] No undefined symbols or orphan references
- [ ] Proofread for grammar and typos

### DL Concepts (5 pts)

- [ ] Problem structure ↔ model structure (permutation invariance)
- [ ] Learned vs. non-learned components
- [ ] Input/output representations and dimensions
- [ ] Pre-processing and post-processing steps
- [ ] Loss function (InfoNCE + cross-entropy)
- [ ] Overfitting / generalization analysis
- [ ] Hyperparameters and optimizer choices
- [ ] DL framework and existing code/models used

### Required Sections

- [ ] Team contributions table
- [ ] Complete reference list
- [ ] 4–6 pages (CVPR format, excluding references and appendix)

---

## Writing Tips

1. **Start with results.** Write the experiments section first, then work backwards to ensure the introduction and approach set up the results properly.
2. **One key message per figure/table.** Each visualization should have a clear takeaway stated in the caption.
3. **Use the caption.** CVPR-style papers have detailed captions that can be understood independently.
4. **Quantify everything.** Replace "significantly better" with "7.3% higher accuracy (p < 0.05)."
5. **Be honest about limitations.** Discussing what didn't work and why demonstrates deeper understanding than only reporting successes.
6. **Reference your own tables/figures.** Every table and figure should be referenced in the text.
