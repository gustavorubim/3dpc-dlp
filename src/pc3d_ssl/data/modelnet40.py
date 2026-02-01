"""ModelNet40 dataset with contrastive and supervised modes."""

from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from .download import get_data_dir


class ModelNet40Dataset(Dataset):
    """ModelNet40 point cloud dataset.

    Args:
        data_dir: Root data cache directory.
        split: 'train' or 'test'.
        num_points: Number of points to sample per shape.
        transform: Optional augmentation transform (operates on numpy arrays).
        contrastive: If True, returns (view1, view2, label) with augmented pairs.
            If False, returns (points, label) for supervised training.
    """

    NUM_CLASSES = 40

    def __init__(
        self,
        data_dir: str | Path = "~/.cache/pc3d_ssl",
        split: str = "train",
        num_points: int = 1024,
        transform=None,
        contrastive: bool = False,
    ):
        self.num_points = num_points
        self.transform = transform
        self.contrastive = contrastive
        self.split = split

        data_path = get_data_dir(data_dir)
        self.points, self.labels = self._load_h5_files(data_path, split)

    def _load_h5_files(self, data_path: Path, split: str):
        """Load all HDF5 files for the given split."""
        prefix = "ply_data_train" if split == "train" else "ply_data_test"
        h5_files = sorted(data_path.glob(f"{prefix}*.h5"))
        if not h5_files:
            raise FileNotFoundError(
                f"No HDF5 files found for split '{split}' in {data_path}. "
                "Run download_modelnet40() first."
            )

        all_points = []
        all_labels = []
        for h5_path in h5_files:
            with h5py.File(h5_path, "r") as f:
                all_points.append(f["data"][:].astype(np.float32))
                all_labels.append(f["label"][:].astype(np.int64).squeeze())

        points = np.concatenate(all_points, axis=0)
        labels = np.concatenate(all_labels, axis=0)
        return points, labels

    def _normalize(self, points: np.ndarray) -> np.ndarray:
        """Unit-sphere normalization: center and scale to unit ball."""
        centroid = points.mean(axis=0)
        points = points - centroid
        max_dist = np.max(np.sqrt(np.sum(points**2, axis=1)))
        if max_dist > 0:
            points = points / max_dist
        return points

    def _sample_points(self, points: np.ndarray) -> np.ndarray:
        """Sample or subsample to exactly num_points."""
        N = points.shape[0]
        if N >= self.num_points:
            idx = np.random.choice(N, self.num_points, replace=False)
        else:
            idx = np.random.choice(N, self.num_points, replace=True)
        return points[idx]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        points = self.points[idx].copy()  # (2048, 3)
        label = self.labels[idx]

        points = self._sample_points(points)
        points = self._normalize(points)

        if self.contrastive:
            view1 = self.transform(points.copy()) if self.transform else points.copy()
            view2 = self.transform(points.copy()) if self.transform else points.copy()
            return (
                torch.from_numpy(view1).float(),
                torch.from_numpy(view2).float(),
                torch.tensor(label, dtype=torch.long),
            )
        else:
            if self.transform:
                points = self.transform(points)
            return (
                torch.from_numpy(points).float(),
                torch.tensor(label, dtype=torch.long),
            )


class LabelFractionSampler(Sampler):
    """Stratified sampler that selects a fraction of labeled training data.

    Ensures balanced class representation at any fraction.

    Args:
        labels: Array of integer class labels.
        fraction: Fraction of data to use (0, 1].
        seed: Random seed for reproducible subset selection.
    """

    def __init__(self, labels: np.ndarray, fraction: float = 1.0, seed: int = 42):
        self.labels = np.asarray(labels)
        self.fraction = fraction
        self.seed = seed
        self.indices = self._select_indices()

    def _select_indices(self) -> np.ndarray:
        if self.fraction >= 1.0:
            return np.arange(len(self.labels))

        rng = np.random.RandomState(self.seed)
        classes = np.unique(self.labels)
        selected = []

        for cls in classes:
            cls_indices = np.where(self.labels == cls)[0]
            n_select = max(1, int(len(cls_indices) * self.fraction))
            chosen = rng.choice(cls_indices, n_select, replace=False)
            selected.append(chosen)

        indices = np.concatenate(selected)
        rng.shuffle(indices)
        return indices

    def __iter__(self):
        # Shuffle each epoch with a different permutation
        perm = np.random.permutation(len(self.indices))
        return iter(self.indices[perm])

    def __len__(self) -> int:
        return len(self.indices)
