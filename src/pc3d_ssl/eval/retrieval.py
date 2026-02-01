"""Retrieval evaluation: k-NN accuracy, Recall@K, mAP."""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


class RetrievalEvaluator:
    """Evaluate encoder via nearest-neighbor retrieval in embedding space.

    Args:
        encoder: Encoder network.
        device: Torch device.
    """

    def __init__(self, encoder: nn.Module, device: torch.device | None = None):
        self.encoder = encoder
        self.device = device or torch.device("cpu")

    @torch.no_grad()
    def _extract_features(self, dataloader: DataLoader) -> tuple[np.ndarray, np.ndarray]:
        """Extract L2-normalized features."""
        self.encoder.eval()
        all_features = []
        all_labels = []
        for points, labels in dataloader:
            points = points.to(self.device)
            features = self.encoder(points)
            features = torch.nn.functional.normalize(features, dim=1)
            all_features.append(features.cpu().numpy())
            all_labels.append(labels.numpy())
        return np.concatenate(all_features), np.concatenate(all_labels)

    def evaluate(
        self,
        train_dataset,
        test_dataset,
        k_values: list[int] = [1, 5, 20],
        recall_at_k: list[int] = [1, 5, 10],
        batch_size: int = 256,
        num_workers: int = 4,
        logger=None,
        log_prefix: str = "retrieval",
    ) -> dict:
        """Run retrieval evaluation.

        Args:
            logger: Optional Logger instance for TensorBoard logging.
            log_prefix: Prefix for TensorBoard tags.

        Returns:
            Dict with knn_accuracy, recall_at_k, mAP, and qualitative examples.
        """
        train_loader = DataLoader(
            train_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers
        )
        test_loader = DataLoader(
            test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers
        )

        train_feats, train_labels = self._extract_features(train_loader)
        test_feats, test_labels = self._extract_features(test_loader)

        # Compute distance matrix (using cosine similarity = dot product on L2-normed)
        # test_feats: (N_test, D), train_feats: (N_train, D)
        sim_matrix = test_feats @ train_feats.T  # (N_test, N_train)

        # k-NN accuracy (majority vote)
        max_k = max(max(k_values), max(recall_at_k))
        top_k_idx = np.argsort(-sim_matrix, axis=1)[:, :max_k]  # (N_test, max_k)
        top_k_labels = train_labels[top_k_idx]  # (N_test, max_k)

        knn_results = {}
        for k in k_values:
            neighbors = top_k_labels[:, :k]
            # Majority vote
            preds = np.array([
                np.bincount(row, minlength=40).argmax() for row in neighbors
            ])
            acc = (preds == test_labels).mean()
            knn_results[k] = acc

        # Recall@K
        recall_results = {}
        for k in recall_at_k:
            neighbors = top_k_labels[:, :k]
            # Check if true label appears in top-k
            hits = np.array([
                test_labels[i] in neighbors[i] for i in range(len(test_labels))
            ])
            recall_results[k] = hits.mean()

        # Mean Average Precision
        mAP = self._compute_mAP(sim_matrix, test_labels, train_labels)

        # Qualitative examples: 5 random queries with their top-5 neighbors
        examples = self._get_examples(test_labels, top_k_labels, top_k_idx, n_examples=5)

        if logger is not None:
            for k, acc in knn_results.items():
                logger.log_scalar(f"{log_prefix}/knn_accuracy_k{k}", acc, 0)
            for k, rec in recall_results.items():
                logger.log_scalar(f"{log_prefix}/recall_at_{k}", rec, 0)
            logger.log_scalar(f"{log_prefix}/mAP", mAP, 0)

        return {
            "knn_accuracy": knn_results,
            "recall_at_k": recall_results,
            "mAP": mAP,
            "examples": examples,
        }

    @staticmethod
    def _compute_mAP(
        sim_matrix: np.ndarray,
        query_labels: np.ndarray,
        gallery_labels: np.ndarray,
    ) -> float:
        """Compute mean Average Precision."""
        sorted_idx = np.argsort(-sim_matrix, axis=1)
        aps = []
        for i in range(len(query_labels)):
            retrieved_labels = gallery_labels[sorted_idx[i]]
            relevant = (retrieved_labels == query_labels[i]).astype(float)
            if relevant.sum() == 0:
                continue
            cumsum = np.cumsum(relevant)
            precision_at_k = cumsum / np.arange(1, len(relevant) + 1)
            ap = (precision_at_k * relevant).sum() / relevant.sum()
            aps.append(ap)
        return np.mean(aps) if aps else 0.0

    @staticmethod
    def _get_examples(
        test_labels: np.ndarray,
        top_k_labels: np.ndarray,
        top_k_idx: np.ndarray,
        n_examples: int = 5,
    ) -> list[dict]:
        """Get qualitative retrieval examples."""
        rng = np.random.RandomState(42)
        indices = rng.choice(len(test_labels), min(n_examples, len(test_labels)), replace=False)
        examples = []
        for idx in indices:
            examples.append({
                "query_idx": int(idx),
                "query_label": int(test_labels[idx]),
                "neighbor_labels": top_k_labels[idx, :5].tolist(),
                "neighbor_indices": top_k_idx[idx, :5].tolist(),
            })
        return examples
