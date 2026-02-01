"""PointNet encoder: shared MLPs + max-pool for point cloud feature extraction."""

import torch
import torch.nn as nn


class PointNetEncoder(nn.Module):
    """PointNet encoder that maps (B, N, 3) point clouds to (B, feature_dim) features.

    Architecture: shared MLPs (64 -> 128 -> 1024) with BatchNorm + ReLU,
    followed by global max-pooling.

    Args:
        feature_dim: Output feature dimension (default 1024).
        use_tnet: Whether to use T-Net for input alignment (default False).
    """

    def __init__(self, feature_dim: int = 1024, use_tnet: bool = False):
        super().__init__()
        self.feature_dim = feature_dim
        self.use_tnet = use_tnet

        if use_tnet:
            self.tnet = TNet(k=3)

        # Shared MLPs (applied per-point via Conv1d)
        self.mlp1 = nn.Sequential(
            nn.Conv1d(3, 64, 1),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
        )
        self.mlp2 = nn.Sequential(
            nn.Conv1d(64, 128, 1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
        )
        self.mlp3 = nn.Sequential(
            nn.Conv1d(128, feature_dim, 1),
            nn.BatchNorm1d(feature_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Point cloud tensor of shape (B, N, 3).

        Returns:
            Global feature tensor of shape (B, feature_dim).
        """
        B, N, _ = x.shape

        if self.use_tnet:
            trans = self.tnet(x)
            x = torch.bmm(x, trans)

        # (B, N, 3) -> (B, 3, N) for Conv1d
        x = x.transpose(1, 2)

        x = self.mlp1(x)   # (B, 64, N)
        x = self.mlp2(x)   # (B, 128, N)
        x = self.mlp3(x)   # (B, feature_dim, N)

        # Global max-pool over points
        x = torch.max(x, dim=2)[0]  # (B, feature_dim)
        return x


class TNet(nn.Module):
    """Spatial transformer network for input alignment.

    Predicts a k x k transformation matrix.
    """

    def __init__(self, k: int = 3):
        super().__init__()
        self.k = k

        self.conv1 = nn.Sequential(
            nn.Conv1d(k, 64, 1), nn.BatchNorm1d(64), nn.ReLU(inplace=True)
        )
        self.conv2 = nn.Sequential(
            nn.Conv1d(64, 128, 1), nn.BatchNorm1d(128), nn.ReLU(inplace=True)
        )
        self.conv3 = nn.Sequential(
            nn.Conv1d(128, 1024, 1), nn.BatchNorm1d(1024), nn.ReLU(inplace=True)
        )

        self.fc = nn.Sequential(
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Linear(256, k * k),
        )

        # Initialize to identity
        self.fc[-1].weight.data.zero_()
        self.fc[-1].bias.data.copy_(torch.eye(k).flatten())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Predict transformation matrix.

        Args:
            x: (B, N, k) input.

        Returns:
            (B, k, k) transformation matrix.
        """
        B = x.size(0)
        x = x.transpose(1, 2)  # (B, k, N)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = torch.max(x, dim=2)[0]  # (B, 1024)
        x = self.fc(x)
        x = x.view(B, self.k, self.k)
        return x
