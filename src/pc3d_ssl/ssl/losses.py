"""Contrastive learning losses: InfoNCE and NT-Xent."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class InfoNCELoss(nn.Module):
    """InfoNCE loss for MoCo-style contrastive learning.

    Computes the contrastive loss between query embeddings and a set of
    key embeddings (positive + negatives from the queue).

    Args:
        temperature: Softmax temperature (default 0.07).
    """

    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature

    def forward(
        self,
        query: torch.Tensor,
        key_pos: torch.Tensor,
        queue: torch.Tensor,
    ) -> torch.Tensor:
        """Compute InfoNCE loss.

        Args:
            query: (B, D) L2-normalized query embeddings.
            key_pos: (B, D) L2-normalized positive key embeddings.
            queue: (D, K) L2-normalized negative key embeddings from queue.

        Returns:
            Scalar loss.
        """
        # Positive logits: (B, 1)
        l_pos = torch.einsum("bd,bd->b", query, key_pos).unsqueeze(-1)

        # Negative logits: (B, K)
        l_neg = torch.einsum("bd,dk->bk", query, queue)

        # Logits: (B, 1+K), positives first
        logits = torch.cat([l_pos, l_neg], dim=1) / self.temperature

        # Labels: positive is always at index 0
        labels = torch.zeros(logits.shape[0], dtype=torch.long, device=logits.device)

        return F.cross_entropy(logits, labels)


class NTXentLoss(nn.Module):
    """NT-Xent (Normalized Temperature-scaled Cross-Entropy) loss for SimCLR.

    Treats the other view of the same sample as positive and all other
    samples in the batch as negatives.

    Args:
        temperature: Softmax temperature (default 0.5).
    """

    def __init__(self, temperature: float = 0.5):
        super().__init__()
        self.temperature = temperature

    def forward(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        """Compute NT-Xent loss.

        Args:
            z1: (B, D) L2-normalized embeddings from view 1.
            z2: (B, D) L2-normalized embeddings from view 2.

        Returns:
            Scalar loss.
        """
        B = z1.shape[0]
        device = z1.device

        # Concatenate both views: (2B, D)
        z = torch.cat([z1, z2], dim=0)

        # Similarity matrix: (2B, 2B)
        sim = torch.mm(z, z.t()) / self.temperature

        # Mask out self-similarity on the diagonal
        mask = torch.eye(2 * B, dtype=torch.bool, device=device)
        sim.masked_fill_(mask, -1e9)

        # Labels: positive pair for sample i is at i+B (and vice versa)
        labels = torch.cat([torch.arange(B, 2 * B), torch.arange(B)]).to(device)

        return F.cross_entropy(sim, labels)
