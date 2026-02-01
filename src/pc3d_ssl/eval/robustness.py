"""Robustness evaluation: test-time corruptions."""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


class RobustnessEvaluator:
    """Evaluate model robustness to test-time corruptions.

    Applies various corruptions at increasing severities and measures
    accuracy degradation.

    Args:
        encoder: Encoder network.
        classifier: Linear classifier head.
        device: Torch device.
    """

    def __init__(
        self,
        encoder: nn.Module,
        classifier: nn.Module,
        device: torch.device | None = None,
    ):
        self.encoder = encoder
        self.classifier = classifier
        self.device = device or torch.device("cpu")

    @torch.no_grad()
    def _evaluate_accuracy(self, dataloader: DataLoader, corruption_fn=None) -> float:
        """Evaluate accuracy with optional corruption applied to inputs."""
        self.encoder.eval()
        self.classifier.eval()
        correct = 0
        total = 0

        for points, labels in dataloader:
            if corruption_fn is not None:
                # Apply corruption to numpy, then back to tensor
                points_np = points.numpy()
                corrupted = np.stack([corruption_fn(p) for p in points_np])
                points = torch.from_numpy(corrupted).float()

            points = points.to(self.device)
            labels = labels.to(self.device)
            features = self.encoder(points)
            logits = self.classifier(features)
            correct += (logits.argmax(1) == labels).sum().item()
            total += len(labels)

        return correct / max(total, 1)

    def evaluate(
        self,
        test_dataset,
        noise_sigmas: list[float] = [0.01, 0.02, 0.05, 0.1],
        dropout_ratios: list[float] = [0.1, 0.3, 0.5],
        rotation_angles: list[float] = [15, 30, 45, 90, 180],
        batch_size: int = 256,
        num_workers: int = 4,
        logger=None,
        log_prefix: str = "robustness",
    ) -> dict:
        """Run robustness evaluation across corruption types and severities.

        Args:
            logger: Optional Logger instance for TensorBoard logging.
            log_prefix: Prefix for TensorBoard tags.

        Returns:
            Dict with corruption type -> {severity: accuracy}.
        """
        test_loader = DataLoader(
            test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers
        )

        # Baseline (clean)
        clean_acc = self._evaluate_accuracy(test_loader)

        results = {"clean": clean_acc}

        # Gaussian noise
        def _make_noise_fn(s):
            def fn(pts):
                return pts + np.clip(
                    np.random.normal(0, s, pts.shape), -3 * s, 3 * s
                ).astype(np.float32)
            return fn

        noise_results = {}
        for sigma in noise_sigmas:
            noise_results[sigma] = self._evaluate_accuracy(test_loader, _make_noise_fn(sigma))
        results["gaussian_noise"] = noise_results

        # Point dropout
        dropout_results = {}
        for ratio in dropout_ratios:
            def dropout_fn(pts, r=ratio):
                N = len(pts)
                n_drop = int(N * r)
                keep = np.random.choice(N, N - n_drop, replace=False)
                kept = pts[keep]
                # Pad back
                pad = np.random.choice(len(kept), n_drop, replace=True)
                return np.concatenate([kept, kept[pad]], axis=0)

            dropout_results[ratio] = self._evaluate_accuracy(test_loader, dropout_fn)
        results["point_dropout"] = dropout_results

        # Rotation perturbation (z-axis)
        rotation_z_results = {}
        for angle in rotation_angles:
            def rot_fn(pts, a=angle):
                theta = np.random.uniform(-a, a) * np.pi / 180
                c, s = np.cos(theta), np.sin(theta)
                R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float32)
                return pts @ R.T

            rotation_z_results[angle] = self._evaluate_accuracy(test_loader, rot_fn)
        results["rotation_z"] = rotation_z_results

        # Rotation perturbation (SO(3))
        rotation_so3_results = {}
        for angle in rotation_angles:
            def rot_so3_fn(pts, a=angle):
                max_rad = a * np.pi / 180
                axis = np.random.randn(3)
                axis = axis / (np.linalg.norm(axis) + 1e-8)
                theta = np.random.uniform(0, max_rad)
                K = np.array([
                    [0, -axis[2], axis[1]],
                    [axis[2], 0, -axis[0]],
                    [-axis[1], axis[0], 0],
                ], dtype=np.float32)
                R = np.eye(3, dtype=np.float32) + np.sin(theta) * K + (1 - np.cos(theta)) * (K @ K)
                return pts @ R.T

            rotation_so3_results[angle] = self._evaluate_accuracy(test_loader, rot_so3_fn)
        results["rotation_so3"] = rotation_so3_results

        # Summary table
        results["summary"] = self._make_summary(results)

        if logger is not None:
            logger.log_scalar(f"{log_prefix}/clean_accuracy", clean_acc, 0)
            for sigma, acc in noise_results.items():
                logger.log_scalar(f"{log_prefix}/gaussian_noise/sigma_{sigma}", acc, 0)
            for ratio, acc in dropout_results.items():
                logger.log_scalar(f"{log_prefix}/point_dropout/ratio_{ratio}", acc, 0)
            for angle, acc in rotation_z_results.items():
                logger.log_scalar(f"{log_prefix}/rotation_z/angle_{angle}", acc, 0)
            for angle, acc in rotation_so3_results.items():
                logger.log_scalar(f"{log_prefix}/rotation_so3/angle_{angle}", acc, 0)

        return results

    @staticmethod
    def _make_summary(results: dict) -> dict:
        """Create a summary of robustness results."""
        summary = {"clean_accuracy": results["clean"]}

        for corruption in ["gaussian_noise", "point_dropout", "rotation_z", "rotation_so3"]:
            if corruption in results and isinstance(results[corruption], dict):
                accs = list(results[corruption].values())
                summary[f"{corruption}_mean"] = np.mean(accs)
                summary[f"{corruption}_min"] = np.min(accs)
                # Relative drop from clean
                summary[f"{corruption}_mean_drop"] = results["clean"] - np.mean(accs)

        return summary
