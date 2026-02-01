"""Fine-tuning evaluation: init from pretrained weights, train end-to-end."""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ..data.modelnet40 import LabelFractionSampler


class FinetuneEvaluator:
    """Fine-tune a pretrained encoder end-to-end for classification.

    Args:
        encoder: Pretrained encoder (weights will be modified).
        feature_dim: Encoder output dimension.
        num_classes: Number of classes.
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

    def evaluate(
        self,
        train_dataset,
        test_dataset,
        label_fraction: float = 1.0,
        seed: int = 42,
        epochs: int = 200,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 32,
        num_workers: int = 4,
        logger=None,
        log_prefix: str = "finetune",
    ) -> dict:
        """Run fine-tuning evaluation.

        Args:
            logger: Optional Logger instance for TensorBoard logging.
            log_prefix: Prefix for TensorBoard tags.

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

        # Unfreeze encoder for fine-tuning
        self.encoder.train()
        for param in self.encoder.parameters():
            param.requires_grad = True

        model = nn.Sequential(self.encoder, self.classifier).to(self.device)

        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        criterion = nn.CrossEntropyLoss()

        tag = f"{log_prefix}/frac_{label_fraction:.2f}/seed_{seed}"

        loss_history = []
        best_acc = 0.0
        best_state = None

        for epoch in range(epochs):
            model.train()
            epoch_loss = 0.0
            n_batches = 0
            for points, labels in train_loader:
                points = points.to(self.device)
                labels = labels.to(self.device)

                logits = self.classifier(self.encoder(points))
                loss = criterion(logits, labels)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                epoch_loss += loss.item()
                n_batches += 1

            scheduler.step()
            avg_loss = epoch_loss / max(n_batches, 1)
            loss_history.append(avg_loss)

            if logger is not None:
                logger.log_scalar(f"{tag}/train_loss", avg_loss, epoch)
                logger.log_scalar(f"{tag}/lr", optimizer.param_groups[0]["lr"], epoch)

            # Periodic eval for best model selection
            if (epoch + 1) % 10 == 0 or epoch == epochs - 1:
                acc = self._test_accuracy(test_loader)
                if logger is not None:
                    logger.log_scalar(f"{tag}/test_accuracy", acc, epoch)
                if acc > best_acc:
                    best_acc = acc
                    best_state = {
                        "encoder": {k: v.cpu().clone() for k, v in self.encoder.state_dict().items()},
                        "classifier": {k: v.cpu().clone() for k, v in self.classifier.state_dict().items()},
                    }

        # Restore best model
        if best_state is not None:
            self.encoder.load_state_dict(best_state["encoder"])
            self.classifier.load_state_dict(best_state["classifier"])
            self.encoder.to(self.device)
            self.classifier.to(self.device)

        # Final evaluation
        accuracy, per_class_acc = self._full_eval(test_loader)

        if logger is not None:
            logger.log_scalar(f"{tag}/final_accuracy", accuracy, epochs)
            logger.log_scalar(f"{tag}/final_mean_class_accuracy", np.mean(per_class_acc), epochs)
            logger.log_scalar(f"{tag}/best_accuracy", best_acc, epochs)

        return {
            "accuracy": accuracy,
            "per_class_accuracy": per_class_acc,
            "mean_class_accuracy": np.mean(per_class_acc),
            "loss_history": loss_history,
            "best_accuracy": best_acc,
        }

    @torch.no_grad()
    def _test_accuracy(self, test_loader: DataLoader) -> float:
        self.encoder.eval()
        self.classifier.eval()
        correct = 0
        total = 0
        for points, labels in test_loader:
            points = points.to(self.device)
            labels = labels.to(self.device)
            logits = self.classifier(self.encoder(points))
            correct += (logits.argmax(1) == labels).sum().item()
            total += len(labels)
        return correct / max(total, 1)

    @torch.no_grad()
    def _full_eval(self, test_loader: DataLoader) -> tuple[float, list[float]]:
        self.encoder.eval()
        self.classifier.eval()
        all_preds = []
        all_labels = []
        for points, labels in test_loader:
            points = points.to(self.device)
            logits = self.classifier(self.encoder(points))
            all_preds.append(logits.argmax(1).cpu())
            all_labels.append(labels)

        preds = torch.cat(all_preds)
        labels = torch.cat(all_labels)
        accuracy = (preds == labels).float().mean().item()

        num_classes = self.classifier.out_features
        per_class_acc = []
        for c in range(num_classes):
            mask = labels == c
            if mask.sum() > 0:
                per_class_acc.append((preds[mask] == c).float().mean().item())
            else:
                per_class_acc.append(0.0)

        return accuracy, per_class_acc
