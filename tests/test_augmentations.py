"""Tests for point cloud augmentations."""

import numpy as np
import pytest

from pc3d_ssl.data.augmentations import (
    Compose,
    LocalPatchDropout,
    RandomJitter,
    RandomPointDropout,
    RandomRotation,
    RandomScale,
    RandomShear,
    RandomSubsample,
    RandomTranslation,
    build_augmentation,
)


@pytest.fixture
def sample_points():
    """Generate a sample point cloud."""
    np.random.seed(42)
    return np.random.randn(1024, 3).astype(np.float32)


class TestShapePreservation:
    """All transforms should preserve (N, 3) shape."""

    def test_rotation_preserves_shape(self, sample_points):
        t = RandomRotation(axis="z", angle_range=180)
        result = t(sample_points)
        assert result.shape == sample_points.shape

    def test_rotation_so3_preserves_shape(self, sample_points):
        t = RandomRotation(axis="so3", angle_range=180)
        result = t(sample_points)
        assert result.shape == sample_points.shape

    def test_jitter_preserves_shape(self, sample_points):
        t = RandomJitter(sigma=0.01, clip=0.05)
        result = t(sample_points)
        assert result.shape == sample_points.shape

    def test_scale_preserves_shape(self, sample_points):
        t = RandomScale(low=0.8, high=1.2)
        result = t(sample_points)
        assert result.shape == sample_points.shape

    def test_translation_preserves_shape(self, sample_points):
        t = RandomTranslation(magnitude=0.1)
        result = t(sample_points)
        assert result.shape == sample_points.shape

    def test_dropout_preserves_shape(self, sample_points):
        t = RandomPointDropout(max_ratio=0.5)
        result = t(sample_points)
        assert result.shape == sample_points.shape

    def test_subsample_preserves_shape(self, sample_points):
        t = RandomSubsample(ratio=0.5, method="random")
        result = t(sample_points)
        assert result.shape == sample_points.shape

    def test_subsample_fps_preserves_shape(self, sample_points):
        t = RandomSubsample(ratio=0.5, method="fps")
        result = t(sample_points)
        assert result.shape == sample_points.shape

    def test_shear_preserves_shape(self, sample_points):
        t = RandomShear(magnitude=0.1)
        result = t(sample_points)
        assert result.shape == sample_points.shape

    def test_local_patch_dropout_preserves_shape(self, sample_points):
        t = LocalPatchDropout(num_patches=3, k=10)
        result = t(sample_points)
        assert result.shape == sample_points.shape

    def test_compose_preserves_shape(self, sample_points):
        t = Compose([
            RandomScale(low=0.8, high=1.2),
            RandomJitter(sigma=0.01, clip=0.05),
            RandomRotation(axis="z", angle_range=15),
        ])
        result = t(sample_points)
        assert result.shape == sample_points.shape


class TestStochasticity:
    """Transforms should produce different outputs on repeated calls."""

    def test_rotation_is_stochastic(self, sample_points):
        t = RandomRotation(axis="z", angle_range=180)
        r1 = t(sample_points.copy())
        r2 = t(sample_points.copy())
        assert not np.allclose(r1, r2)

    def test_jitter_is_stochastic(self, sample_points):
        t = RandomJitter(sigma=0.01, clip=0.05)
        r1 = t(sample_points.copy())
        r2 = t(sample_points.copy())
        assert not np.allclose(r1, r2)

    def test_scale_is_stochastic(self, sample_points):
        t = RandomScale(low=0.5, high=1.5)
        r1 = t(sample_points.copy())
        r2 = t(sample_points.copy())
        # With range 0.5-1.5, highly unlikely to get the same scale twice
        assert not np.allclose(r1, r2)


class TestIdentityAtPZero:
    """Transforms with p=0 should return input unchanged."""

    def test_rotation_identity(self, sample_points):
        t = RandomRotation(axis="z", angle_range=180, p=0.0)
        result = t(sample_points.copy())
        np.testing.assert_array_equal(result, sample_points)

    def test_jitter_identity(self, sample_points):
        t = RandomJitter(sigma=0.01, clip=0.05, p=0.0)
        result = t(sample_points.copy())
        np.testing.assert_array_equal(result, sample_points)

    def test_scale_identity(self, sample_points):
        t = RandomScale(low=0.8, high=1.2, p=0.0)
        result = t(sample_points.copy())
        np.testing.assert_array_equal(result, sample_points)

    def test_translation_identity(self, sample_points):
        t = RandomTranslation(magnitude=0.1, p=0.0)
        result = t(sample_points.copy())
        np.testing.assert_array_equal(result, sample_points)

    def test_dropout_identity(self, sample_points):
        t = RandomPointDropout(max_ratio=0.5, p=0.0)
        result = t(sample_points.copy())
        np.testing.assert_array_equal(result, sample_points)

    def test_shear_identity(self, sample_points):
        t = RandomShear(magnitude=0.1, p=0.0)
        result = t(sample_points.copy())
        np.testing.assert_array_equal(result, sample_points)


class TestRotationProperties:
    """Rotation-specific property tests."""

    def test_rotation_preserves_distances(self, sample_points):
        """Rotation should preserve pairwise distances (isometry)."""
        t = RandomRotation(axis="z", angle_range=180)
        rotated = t(sample_points)
        # Check distances between first 10 points
        orig_dists = np.sqrt(np.sum((sample_points[:10, None] - sample_points[None, :10]) ** 2, axis=-1))
        rot_dists = np.sqrt(np.sum((rotated[:10, None] - rotated[None, :10]) ** 2, axis=-1))
        np.testing.assert_allclose(orig_dists, rot_dists, atol=1e-5)

    def test_so3_rotation_preserves_distances(self, sample_points):
        t = RandomRotation(axis="so3", angle_range=180)
        rotated = t(sample_points)
        orig_dists = np.sqrt(np.sum((sample_points[:10, None] - sample_points[None, :10]) ** 2, axis=-1))
        rot_dists = np.sqrt(np.sum((rotated[:10, None] - rotated[None, :10]) ** 2, axis=-1))
        np.testing.assert_allclose(orig_dists, rot_dists, atol=1e-5)


class TestJitterProperties:
    """Jitter should be bounded by clip parameter."""

    def test_jitter_bounded(self, sample_points):
        clip = 0.05
        t = RandomJitter(sigma=0.5, clip=clip)  # Large sigma, tight clip
        result = t(sample_points.copy())
        diff = np.abs(result - sample_points)
        assert np.all(diff <= clip + 1e-7)


class TestBuildAugmentation:
    """Test config-based augmentation building."""

    def test_build_from_config(self, sample_points):
        config = [
            {"name": "RandomScale", "low": 0.8, "high": 1.2},
            {"name": "RandomJitter", "sigma": 0.01, "clip": 0.05},
        ]
        transform = build_augmentation(config)
        result = transform(sample_points)
        assert result.shape == sample_points.shape

    def test_build_unknown_raises(self):
        with pytest.raises(ValueError, match="Unknown augmentation"):
            build_augmentation([{"name": "UnknownTransform"}])

    def test_build_empty(self, sample_points):
        transform = build_augmentation([])
        result = transform(sample_points.copy())
        np.testing.assert_array_equal(result, sample_points)
