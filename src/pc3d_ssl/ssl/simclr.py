"""SimCLR: Simple Contrastive Learning of Visual Representations (adapted for point clouds).

Note: SimCLR relies on large batch sizes (4096+) for sufficient negatives.
At small batch sizes (32-64), it is expected to underperform MoCo v2.
"""

import torch
import torch.nn as nn

from ..ssl.losses import NTXentLoss


class SimCLR(nn.Module):
    """SimCLR framework for self-supervised contrastive learning.

    Uses in-batch negatives with NT-Xent loss.

    Args:
        encoder: Backbone encoder network.
        projection_head: Projection head MLP.
        temperature: NT-Xent temperature (default 0.5).
    """

    def __init__(
        self,
        encoder: nn.Module,
        projection_head: nn.Module,
        temperature: float = 0.5,
    ):
        super().__init__()
        self.encoder = encoder
        self.proj = projection_head
        self.criterion = NTXentLoss(temperature=temperature)

    def forward(
        self, view1: torch.Tensor, view2: torch.Tensor
    ) -> tuple[torch.Tensor, dict]:
        """Forward pass computing SimCLR contrastive loss.

        Args:
            view1: (B, N, 3) first augmented view.
            view2: (B, N, 3) second augmented view.

        Returns:
            Tuple of (loss, metrics_dict).
        """
        z1 = self.proj(self.encoder(view1))  # (B, D)
        z2 = self.proj(self.encoder(view2))  # (B, D)

        loss = self.criterion(z1, z2)

        metrics = {
            "loss": loss.item(),
        }
        return loss, metrics

    def get_encoder(self) -> nn.Module:
        """Return the encoder (for downstream evaluation)."""
        return self.encoder
