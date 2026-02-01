"""Lightweight set-attention transformer encoder for point clouds."""

import torch
import torch.nn as nn


class SetTransformerEncoder(nn.Module):
    """Lightweight set-attention encoder for point clouds.

    Uses learnable [CLS] token, pre-norm (LayerNorm before attention),
    and multi-head self-attention.

    Args:
        feature_dim: Output feature dimension (matches PointNet interface).
        input_dim: Per-point input dimension (default 3 for XYZ).
        num_layers: Number of transformer layers.
        num_heads: Number of attention heads.
        dim: Internal transformer dimension.
        dropout: Dropout rate.
    """

    def __init__(
        self,
        feature_dim: int = 1024,
        input_dim: int = 3,
        num_layers: int = 2,
        num_heads: int = 4,
        dim: int = 256,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.feature_dim = feature_dim
        self.dim = dim

        # Linear embedding from input_dim to transformer dim
        self.input_proj = nn.Linear(input_dim, dim)

        # Learnable [CLS] token
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim) * 0.02)

        # Positional encoding is not used (point clouds are unordered sets)

        # Pre-norm transformer layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=num_heads,
            dim_feedforward=dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,  # pre-norm
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(dim)

        # Project CLS token output to feature_dim
        self.output_proj = nn.Linear(dim, feature_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Point cloud tensor of shape (B, N, 3).

        Returns:
            Global feature tensor of shape (B, feature_dim).
        """
        B, N, _ = x.shape

        # Project input to transformer dimension
        x = self.input_proj(x)  # (B, N, dim)

        # Prepend [CLS] token
        cls_tokens = self.cls_token.expand(B, -1, -1)  # (B, 1, dim)
        x = torch.cat([cls_tokens, x], dim=1)  # (B, N+1, dim)

        # Transformer encoding
        x = self.transformer(x)  # (B, N+1, dim)

        # Extract [CLS] token output
        cls_out = self.norm(x[:, 0])  # (B, dim)

        # Project to feature_dim
        return self.output_proj(cls_out)  # (B, feature_dim)
