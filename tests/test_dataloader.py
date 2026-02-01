"""Tests for ModelNet40 dataset and data loading."""

import numpy as np
import pytest
import torch

from pc3d_ssl.data.augmentations import RandomJitter, Compose
from pc3d_ssl.data.modelnet40 import LabelFractionSampler


class TestLabelFractionSampler:
    """Test stratified label-fraction sampler."""

    @pytest.fixture
    def labels(self):
        """Create synthetic labels: 100 samples per class, 10 classes."""
        return np.repeat(np.arange(10), 100)

    def test_full_fraction_returns_all(self, labels):
        sampler = LabelFractionSampler(labels, fraction=1.0, seed=42)
        assert len(sampler) == len(labels)

    def test_half_fraction(self, labels):
        sampler = LabelFractionSampler(labels, fraction=0.5, seed=42)
        # 50 per class * 10 classes = 500
        assert len(sampler) == 500

    def test_small_fraction_at_least_one_per_class(self, labels):
        sampler = LabelFractionSampler(labels, fraction=0.001, seed=42)
        # Should have at least 1 per class = 10
        selected_labels = labels[sampler.indices]
        for c in range(10):
            assert np.sum(selected_labels == c) >= 1

    def test_stratified_balance(self, labels):
        """At 10%, each class should have ~10 samples."""
        sampler = LabelFractionSampler(labels, fraction=0.1, seed=42)
        selected_labels = labels[sampler.indices]
        counts = [np.sum(selected_labels == c) for c in range(10)]
        assert all(c == 10 for c in counts)

    def test_reproducibility(self, labels):
        s1 = LabelFractionSampler(labels, fraction=0.1, seed=42)
        s2 = LabelFractionSampler(labels, fraction=0.1, seed=42)
        np.testing.assert_array_equal(sorted(s1.indices), sorted(s2.indices))

    def test_different_seeds_differ(self, labels):
        s1 = LabelFractionSampler(labels, fraction=0.1, seed=42)
        s2 = LabelFractionSampler(labels, fraction=0.1, seed=123)
        # Very unlikely to be identical
        assert not np.array_equal(sorted(s1.indices), sorted(s2.indices))

    def test_iteration(self, labels):
        sampler = LabelFractionSampler(labels, fraction=0.1, seed=42)
        indices = list(sampler)
        assert len(indices) == len(sampler)
        # All indices valid
        assert all(0 <= i < len(labels) for i in indices)


class TestModelNet40DatasetMocked:
    """Test dataset behavior using synthetic data (no download needed)."""

    def test_contrastive_returns_three_items(self):
        """Contrastive mode should return (view1, view2, label)."""
        # We can test the interface without downloading by mocking
        from unittest.mock import patch

        fake_points = np.random.randn(100, 2048, 3).astype(np.float32)
        fake_labels = np.random.randint(0, 40, 100).astype(np.int64)

        with patch("pc3d_ssl.data.modelnet40.get_data_dir"):
            from pc3d_ssl.data.modelnet40 import ModelNet40Dataset
            ds = ModelNet40Dataset.__new__(ModelNet40Dataset)
            ds.points = fake_points
            ds.labels = fake_labels
            ds.num_points = 1024
            ds.transform = None
            ds.contrastive = True
            ds.split = "train"

            v1, v2, label = ds[0]
            assert isinstance(v1, torch.Tensor)
            assert isinstance(v2, torch.Tensor)
            assert v1.shape == (1024, 3)
            assert v2.shape == (1024, 3)
            assert label.dtype == torch.long

    def test_supervised_returns_two_items(self):

        fake_points = np.random.randn(100, 2048, 3).astype(np.float32)
        fake_labels = np.random.randint(0, 40, 100).astype(np.int64)

        from pc3d_ssl.data.modelnet40 import ModelNet40Dataset
        ds = ModelNet40Dataset.__new__(ModelNet40Dataset)
        ds.points = fake_points
        ds.labels = fake_labels
        ds.num_points = 1024
        ds.transform = None
        ds.contrastive = False
        ds.split = "train"

        points, label = ds[0]
        assert points.shape == (1024, 3)
        assert label.dtype == torch.long

    def test_contrastive_with_augmentation(self):
        """Views should differ when augmentation is applied."""
        fake_points = np.random.randn(10, 2048, 3).astype(np.float32)
        fake_labels = np.random.randint(0, 40, 10).astype(np.int64)

        transform = Compose([RandomJitter(sigma=0.1, clip=0.5)])

        from pc3d_ssl.data.modelnet40 import ModelNet40Dataset
        ds = ModelNet40Dataset.__new__(ModelNet40Dataset)
        ds.points = fake_points
        ds.labels = fake_labels
        ds.num_points = 1024
        ds.transform = transform
        ds.contrastive = True
        ds.split = "train"

        v1, v2, _ = ds[0]
        # Views should be different due to stochastic augmentation
        assert not torch.allclose(v1, v2)

    def test_normalization(self):
        """Points should be unit-sphere normalized."""
        fake_points = np.random.randn(10, 2048, 3).astype(np.float32) * 100
        fake_labels = np.zeros(10, dtype=np.int64)

        from pc3d_ssl.data.modelnet40 import ModelNet40Dataset
        ds = ModelNet40Dataset.__new__(ModelNet40Dataset)
        ds.points = fake_points
        ds.labels = fake_labels
        ds.num_points = 1024
        ds.transform = None
        ds.contrastive = False
        ds.split = "train"

        points, _ = ds[0]
        # Max distance from origin should be ~1.0
        dists = torch.sqrt(torch.sum(points ** 2, dim=1))
        assert dists.max().item() <= 1.0 + 1e-5
