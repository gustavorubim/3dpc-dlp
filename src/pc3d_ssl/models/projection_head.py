"""MLP projection head for contrastive learning."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ProjectionHead(nn.Module):
    """2-layer MLP projection head with BN + ReLU and L2-normalized output.

    Maps encoder features to a lower-dimensional embedding space for
    contrastive loss computation.

    Args:
        input_dim: Dimension of encoder output (default 1024).
        hidden_dim: Hidden layer dimension (default 1024).
        output_dim: Output embedding dimension (default 128).
    """

    def __init__(self, input_dim: int = 1024, hidden_dim: int = 1024, output_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with L2 normalization.

        Args:
            x: (B, input_dim) encoder features.

        Returns:
            (B, output_dim) L2-normalized embeddings.
        """
        x = self.net(x)
        return F.normalize(x, dim=1)
