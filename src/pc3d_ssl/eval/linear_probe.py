"""Linear probe evaluation: frozen encoder + linear classifier."""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ..data.modelnet40 import LabelFractionSampler


class LinearProbeEvaluator:
    """Evaluate encoder quality via linear probing.

    Freezes the encoder and trains a linear classifier on top.

    Args:
        encoder: Pretrained encoder network.
        feature_dim: Encoder output dimension.
        num_classes: Number of classification classes.
        device: Torch device.
    """

    def __init__(
        self,
        encoder: nn.Module,
        feature_dim: int = 1024,
        num_classes: int = 40,
        device: torch.device | None = None,
    ):
        self.encoder = encoder
        self.device = device or torch.device("cpu")
        self.classifier = nn.Linear(feature_dim, num_classes).to(self.device)

        # Freeze encoder
        self.encoder.eval()
        for param in self.encoder.parameters():
            param.requires_grad = False

    @torch.no_grad()
    def _extract_features(self, dataloader: DataLoader) -> tuple[np.ndarray, np.ndarray]:
        """Extract features from the frozen encoder."""
        self.encoder.eval()
        all_features = []
        all_labels = []

        for points, labels in dataloader:
            points = points.to(self.device)
            features = self.encoder(points)
            all_features.append(features.cpu().numpy())
            all_labels.append(labels.numpy())

        return np.concatenate(all_features), np.concatenate(all_labels)

    def evaluate(
        self,
        train_dataset,
        test_dataset,
        label_fraction: float = 1.0,
        seed: int = 42,
        epochs: int = 100,
        lr: float = 30.0,
        weight_decay: float = 0.0,
        batch_size: int = 256,
        num_workers: int = 4,
    ) -> dict:
        """Run linear probe evaluation.

        Returns:
            Dict with 'accuracy', 'per_class_accuracy', 'loss_history'.
        """
        # Build data loaders
        if label_fraction < 1.0:
            sampler = LabelFractionSampler(
                train_dataset.labels, fraction=label_fraction, seed=seed
            )
            train_loader = DataLoader(
                train_dataset, batch_size=batch_size, sampler=sampler, num_workers=num_workers
            )
        else:
            train_loader = DataLoader(
                train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers
            )

        test_loader = DataLoader(
            test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers
        )

        # Extract features once (much faster than forward pass each epoch)
        train_features, train_labels = self._extract_features(train_loader)
        test_features, test_labels = self._extract_features(test_loader)

        # If using label fraction, filter to sampled indices
        if label_fraction < 1.0:
            idx = sampler.indices
            train_features = train_features[idx] if len(train_features) > len(idx) else train_features
            train_labels = train_labels[idx] if len(train_labels) > len(idx) else train_labels

        # Train linear classifier
        train_feat_t = torch.from_numpy(train_features).float().to(self.device)
        train_lab_t = torch.from_numpy(train_labels).long().to(self.device)
        test_feat_t = torch.from_numpy(test_features).float().to(self.device)
        test_lab_t = torch.from_numpy(test_labels).long().to(self.device)

        # Reset classifier
        self.classifier.reset_parameters()
        optimizer = torch.optim.SGD(
            self.classifier.parameters(), lr=lr, weight_decay=weight_decay, momentum=0.9
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        criterion = nn.CrossEntropyLoss()

        loss_history = []
        for epoch in range(epochs):
            self.classifier.train()
            # Mini-batch training on extracted features
            perm = torch.randperm(len(train_feat_t))
            epoch_loss = 0.0
            n_batches = 0
            for i in range(0, len(train_feat_t), batch_size):
                idx = perm[i : i + batch_size]
                logits = self.classifier(train_feat_t[idx])
                loss = criterion(logits, train_lab_t[idx])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
                n_batches += 1
            scheduler.step()
            loss_history.append(epoch_loss / max(n_batches, 1))

        # Evaluate
        self.classifier.eval()
        with torch.no_grad():
            logits = self.classifier(test_feat_t)
            preds = logits.argmax(dim=1)
            accuracy = (preds == test_lab_t).float().mean().item()

            # Per-class accuracy
            num_classes = self.classifier.out_features
            per_class_acc = []
            for c in range(num_classes):
                mask = test_lab_t == c
                if mask.sum() > 0:
                    per_class_acc.append((preds[mask] == c).float().mean().item())
                else:
                    per_class_acc.append(0.0)

        return {
            "accuracy": accuracy,
            "per_class_accuracy": per_class_acc,
            "mean_class_accuracy": np.mean(per_class_acc),
            "loss_history": loss_history,
        }
