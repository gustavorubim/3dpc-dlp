"""MoCo v2: Momentum Contrast with projection head and queue."""

import copy

import torch
import torch.nn as nn

from ..ssl.losses import InfoNCELoss


class MoCoV2(nn.Module):
    """MoCo v2 framework for self-supervised contrastive learning.

    Maintains a momentum-updated encoder and a FIFO queue of negative keys.

    Args:
        encoder: Backbone encoder network (e.g., PointNetEncoder).
        projection_head: Projection head MLP.
        queue_size: Number of negative keys in the queue (default 4096).
        momentum: EMA momentum coefficient (default 0.999).
        temperature: InfoNCE temperature (default 0.07).
    """

    def __init__(
        self,
        encoder: nn.Module,
        projection_head: nn.Module,
        queue_size: int = 4096,
        momentum: float = 0.999,
        temperature: float = 0.07,
    ):
        super().__init__()
        self.queue_size = queue_size
        self.momentum = momentum

        # Query encoder + projection head
        self.encoder_q = encoder
        self.proj_q = projection_head

        # Momentum encoder + projection head (no gradients)
        self.encoder_k = copy.deepcopy(encoder)
        self.proj_k = copy.deepcopy(projection_head)

        for param in self.encoder_k.parameters():
            param.requires_grad = False
        for param in self.proj_k.parameters():
            param.requires_grad = False

        # Loss
        self.criterion = InfoNCELoss(temperature=temperature)

        # Queue: (D, K) buffer of negative keys
        output_dim = self._get_output_dim(projection_head)
        self.register_buffer("queue", torch.randn(output_dim, queue_size))
        self.queue = nn.functional.normalize(self.queue, dim=0)
        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))

    @staticmethod
    def _get_output_dim(proj_head: nn.Module) -> int:
        """Infer projection head output dimension."""
        # Walk the sequential to find the last Linear layer
        for module in reversed(list(proj_head.modules())):
            if isinstance(module, nn.Linear):
                return module.out_features
        raise ValueError("Could not determine projection head output dim")

    @torch.no_grad()
    def _momentum_update(self):
        """Update momentum encoder parameters via EMA."""
        for param_q, param_k in zip(self.encoder_q.parameters(), self.encoder_k.parameters()):
            param_k.data = param_k.data * self.momentum + param_q.data * (1.0 - self.momentum)
        for param_q, param_k in zip(self.proj_q.parameters(), self.proj_k.parameters()):
            param_k.data = param_k.data * self.momentum + param_q.data * (1.0 - self.momentum)

    @torch.no_grad()
    def _dequeue_and_enqueue(self, keys: torch.Tensor):
        """Update the queue with new keys (FIFO)."""
        batch_size = keys.shape[0]
        ptr = int(self.queue_ptr)

        # Handle case where batch doesn't fit exactly
        if ptr + batch_size <= self.queue_size:
            self.queue[:, ptr : ptr + batch_size] = keys.T
        else:
            # Wrap around
            remaining = self.queue_size - ptr
            self.queue[:, ptr:] = keys[:remaining].T
            self.queue[:, : batch_size - remaining] = keys[remaining:].T

        ptr = (ptr + batch_size) % self.queue_size
        self.queue_ptr[0] = ptr

    def forward(
        self, view1: torch.Tensor, view2: torch.Tensor
    ) -> tuple[torch.Tensor, dict]:
        """Forward pass computing MoCo v2 contrastive loss.

        Args:
            view1: (B, N, 3) first augmented view (query).
            view2: (B, N, 3) second augmented view (key).

        Returns:
            Tuple of (loss, metrics_dict).
        """
        # Query features
        q = self.proj_q(self.encoder_q(view1))  # (B, D), already L2-normalized

        # Key features (no gradient)
        with torch.no_grad():
            self._momentum_update()
            k = self.proj_k(self.encoder_k(view2))  # (B, D)

        # Compute loss
        loss = self.criterion(q, k, self.queue.clone().detach())

        # Update queue
        self._dequeue_and_enqueue(k)

        metrics = {
            "loss": loss.item(),
            "queue_ptr": int(self.queue_ptr),
        }
        return loss, metrics

    def get_encoder(self) -> nn.Module:
        """Return the query encoder (for downstream evaluation)."""
        return self.encoder_q
