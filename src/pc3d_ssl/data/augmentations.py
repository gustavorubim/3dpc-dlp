"""Modular, composable point cloud augmentation transforms.

All transforms operate on numpy arrays of shape (N, 3) and return (N', 3).
"""

import numpy as np


class Compose:
    """Chain multiple transforms together."""

    def __init__(self, transforms: list):
        self.transforms = transforms

    def __call__(self, points: np.ndarray) -> np.ndarray:
        for t in self.transforms:
            points = t(points)
        return points

    def __repr__(self) -> str:
        lines = [f"  {t}" for t in self.transforms]
        return "Compose([\n" + "\n".join(lines) + "\n])"


class RandomRotation:
    """Random rotation around a specified axis or full SO(3).

    Args:
        axis: 'x', 'y', 'z', or 'so3' for arbitrary rotation.
        angle_range: Maximum rotation angle in degrees.
        p: Probability of applying the transform.
    """

    def __init__(self, axis: str = "z", angle_range: float = 180.0, p: float = 1.0):
        self.axis = axis.lower()
        self.angle_range = angle_range
        self.p = p

    def __call__(self, points: np.ndarray) -> np.ndarray:
        if np.random.random() > self.p:
            return points
        if self.axis == "so3":
            R = self._random_so3()
        else:
            angle = np.random.uniform(-self.angle_range, self.angle_range) * np.pi / 180.0
            R = self._rotation_matrix(self.axis, angle)
        return points @ R.T

    def _rotation_matrix(self, axis: str, angle: float) -> np.ndarray:
        c, s = np.cos(angle), np.sin(angle)
        if axis == "z":
            return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float32)
        if axis == "y":
            return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float32)
        if axis == "x":
            return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float32)
        raise ValueError(f"Unknown axis: {axis}")

    def _random_so3(self) -> np.ndarray:
        """Generate a uniform random SO(3) rotation matrix."""
        # Angle clipping for SO(3) within angle_range
        max_rad = self.angle_range * np.pi / 180.0
        # Use axis-angle: random axis, random angle in [0, max_rad]
        axis = np.random.randn(3)
        axis = axis / (np.linalg.norm(axis) + 1e-8)
        angle = np.random.uniform(0, max_rad)
        # Rodrigues' formula
        K = np.array([
            [0, -axis[2], axis[1]],
            [axis[2], 0, -axis[0]],
            [-axis[1], axis[0], 0],
        ], dtype=np.float32)
        R = np.eye(3, dtype=np.float32) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)
        return R

    def __repr__(self) -> str:
        return f"RandomRotation(axis={self.axis}, angle_range={self.angle_range}, p={self.p})"


class RandomJitter:
    """Add Gaussian noise to point coordinates.

    Args:
        sigma: Standard deviation of the noise.
        clip: Maximum absolute value to clip noise.
        p: Probability of applying the transform.
    """

    def __init__(self, sigma: float = 0.01, clip: float = 0.05, p: float = 1.0):
        self.sigma = sigma
        self.clip = clip
        self.p = p

    def __call__(self, points: np.ndarray) -> np.ndarray:
        if np.random.random() > self.p:
            return points
        noise = np.clip(
            np.random.normal(0, self.sigma, size=points.shape),
            -self.clip,
            self.clip,
        ).astype(np.float32)
        return points + noise

    def __repr__(self) -> str:
        return f"RandomJitter(sigma={self.sigma}, clip={self.clip}, p={self.p})"


class RandomScale:
    """Uniform random scaling.

    Args:
        low: Minimum scale factor.
        high: Maximum scale factor.
        p: Probability of applying the transform.
    """

    def __init__(self, low: float = 0.8, high: float = 1.2, p: float = 1.0):
        self.low = low
        self.high = high
        self.p = p

    def __call__(self, points: np.ndarray) -> np.ndarray:
        if np.random.random() > self.p:
            return points
        scale = np.random.uniform(self.low, self.high)
        return points * scale

    def __repr__(self) -> str:
        return f"RandomScale(low={self.low}, high={self.high}, p={self.p})"


class RandomTranslation:
    """Random per-axis translation.

    Args:
        magnitude: Maximum shift per axis.
        p: Probability of applying the transform.
    """

    def __init__(self, magnitude: float = 0.1, p: float = 1.0):
        self.magnitude = magnitude
        self.p = p

    def __call__(self, points: np.ndarray) -> np.ndarray:
        if np.random.random() > self.p:
            return points
        shift = np.random.uniform(-self.magnitude, self.magnitude, size=(1, 3)).astype(np.float32)
        return points + shift

    def __repr__(self) -> str:
        return f"RandomTranslation(magnitude={self.magnitude}, p={self.p})"


class RandomPointDropout:
    """Randomly drop a fraction of points (replace with duplicates of remaining).

    Args:
        max_ratio: Maximum fraction of points to drop.
        p: Probability of applying the transform.
    """

    def __init__(self, max_ratio: float = 0.2, p: float = 1.0):
        self.max_ratio = max_ratio
        self.p = p

    def __call__(self, points: np.ndarray) -> np.ndarray:
        if np.random.random() > self.p:
            return points
        N = len(points)
        ratio = np.random.uniform(0, self.max_ratio)
        num_drop = int(N * ratio)
        if num_drop == 0:
            return points
        keep_idx = np.random.choice(N, N - num_drop, replace=False)
        # Pad back to original size by repeating random kept points
        pad_idx = np.random.choice(keep_idx, num_drop, replace=True)
        idx = np.concatenate([keep_idx, pad_idx])
        return points[idx]

    def __repr__(self) -> str:
        return f"RandomPointDropout(max_ratio={self.max_ratio}, p={self.p})"


class RandomSubsample:
    """Subsample points (farthest-point or random).

    Args:
        ratio: Fraction of points to keep (0, 1].
        method: 'random' or 'fps' (farthest-point sampling).
        p: Probability of applying the transform.
    """

    def __init__(self, ratio: float = 0.8, method: str = "random", p: float = 1.0):
        self.ratio = ratio
        self.method = method
        self.p = p

    def __call__(self, points: np.ndarray) -> np.ndarray:
        if np.random.random() > self.p:
            return points
        N = len(points)
        num_keep = max(1, int(N * self.ratio))
        if num_keep >= N:
            return points

        if self.method == "fps":
            idx = self._farthest_point_sample(points, num_keep)
        else:
            idx = np.random.choice(N, num_keep, replace=False)

        kept = points[idx]
        # Pad back to original size
        if len(kept) < N:
            pad_idx = np.random.choice(len(kept), N - len(kept), replace=True)
            kept = np.concatenate([kept, kept[pad_idx]], axis=0)
        return kept

    @staticmethod
    def _farthest_point_sample(points: np.ndarray, num_samples: int) -> np.ndarray:
        """Farthest point sampling."""
        N = len(points)
        selected = np.zeros(num_samples, dtype=np.int64)
        distances = np.full(N, np.inf)
        selected[0] = np.random.randint(N)

        for i in range(1, num_samples):
            dist = np.sum((points - points[selected[i - 1]]) ** 2, axis=1)
            distances = np.minimum(distances, dist)
            selected[i] = np.argmax(distances)
        return selected

    def __repr__(self) -> str:
        return f"RandomSubsample(ratio={self.ratio}, method={self.method}, p={self.p})"


class RandomShear:
    """Apply random shear transformation.

    Args:
        magnitude: Maximum shear factor.
        p: Probability of applying the transform.
    """

    def __init__(self, magnitude: float = 0.1, p: float = 1.0):
        self.magnitude = magnitude
        self.p = p

    def __call__(self, points: np.ndarray) -> np.ndarray:
        if np.random.random() > self.p:
            return points
        shear = np.eye(3, dtype=np.float32)
        shear[0, 1] = np.random.uniform(-self.magnitude, self.magnitude)
        shear[0, 2] = np.random.uniform(-self.magnitude, self.magnitude)
        shear[1, 0] = np.random.uniform(-self.magnitude, self.magnitude)
        shear[1, 2] = np.random.uniform(-self.magnitude, self.magnitude)
        shear[2, 0] = np.random.uniform(-self.magnitude, self.magnitude)
        shear[2, 1] = np.random.uniform(-self.magnitude, self.magnitude)
        return points @ shear.T

    def __repr__(self) -> str:
        return f"RandomShear(magnitude={self.magnitude}, p={self.p})"


class LocalPatchDropout:
    """Drop local k-NN neighborhoods around random seed points.

    Args:
        num_patches: Number of seed points for patch removal.
        k: Number of nearest neighbors per patch.
        p: Probability of applying the transform.
    """

    def __init__(self, num_patches: int = 5, k: int = 20, p: float = 1.0):
        self.num_patches = num_patches
        self.k = k
        self.p = p

    def __call__(self, points: np.ndarray) -> np.ndarray:
        if np.random.random() > self.p:
            return points
        N = len(points)
        drop_mask = np.zeros(N, dtype=bool)

        seeds = np.random.choice(N, min(self.num_patches, N), replace=False)
        for seed in seeds:
            dists = np.sum((points - points[seed]) ** 2, axis=1)
            nn_idx = np.argsort(dists)[: self.k]
            drop_mask[nn_idx] = True

        keep_idx = np.where(~drop_mask)[0]
        if len(keep_idx) == 0:
            return points  # safety: don't drop everything

        # Pad back to original size
        kept = points[keep_idx]
        if len(kept) < N:
            pad_idx = np.random.choice(len(kept), N - len(kept), replace=True)
            kept = np.concatenate([kept, kept[pad_idx]], axis=0)
        return kept

    def __repr__(self) -> str:
        return f"LocalPatchDropout(num_patches={self.num_patches}, k={self.k}, p={self.p})"


def build_augmentation(aug_configs: list[dict]) -> Compose:
    """Build a Compose transform from a list of augmentation config dicts.

    Each dict must have a 'name' key matching a transform class name,
    plus any keyword arguments for that class.
    """
    _registry = {
        "RandomRotation": RandomRotation,
        "RandomJitter": RandomJitter,
        "RandomScale": RandomScale,
        "RandomTranslation": RandomTranslation,
        "RandomPointDropout": RandomPointDropout,
        "RandomSubsample": RandomSubsample,
        "RandomShear": RandomShear,
        "LocalPatchDropout": LocalPatchDropout,
    }
    transforms = []
    for cfg in aug_configs:
        cfg = dict(cfg)  # copy
        name = cfg.pop("name")
        if name not in _registry:
            raise ValueError(f"Unknown augmentation: {name}. Available: {list(_registry.keys())}")
        transforms.append(_registry[name](**cfg))
    return Compose(transforms)
