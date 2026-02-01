"""Tests for MoCo v2 framework."""


import pytest
import torch

from pc3d_ssl.models.pointnet import PointNetEncoder
from pc3d_ssl.models.projection_head import ProjectionHead
from pc3d_ssl.ssl.losses import InfoNCELoss, NTXentLoss
from pc3d_ssl.ssl.moco import MoCoV2
from pc3d_ssl.ssl.simclr import SimCLR


class TestInfoNCELoss:
    def test_loss_is_scalar(self):
        loss_fn = InfoNCELoss(temperature=0.07)
        query = torch.randn(8, 128)
        query = torch.nn.functional.normalize(query, dim=1)
        key_pos = torch.randn(8, 128)
        key_pos = torch.nn.functional.normalize(key_pos, dim=1)
        queue = torch.randn(128, 256)
        queue = torch.nn.functional.normalize(queue, dim=0)

        loss = loss_fn(query, key_pos, queue)
        assert loss.ndim == 0
        assert loss.item() > 0

    def test_loss_decreases_with_aligned_pairs(self):
        loss_fn = InfoNCELoss(temperature=0.07)
        queue = torch.nn.functional.normalize(torch.randn(128, 256), dim=0)

        # Random pairs
        q_rand = torch.nn.functional.normalize(torch.randn(8, 128), dim=1)
        k_rand = torch.nn.functional.normalize(torch.randn(8, 128), dim=1)
        loss_rand = loss_fn(q_rand, k_rand, queue)

        # Aligned pairs (same vector)
        q_aligned = torch.nn.functional.normalize(torch.randn(8, 128), dim=1)
        loss_aligned = loss_fn(q_aligned, q_aligned.clone(), queue)

        assert loss_aligned.item() < loss_rand.item()


class TestNTXentLoss:
    def test_loss_is_scalar(self):
        loss_fn = NTXentLoss(temperature=0.5)
        z1 = torch.nn.functional.normalize(torch.randn(8, 128), dim=1)
        z2 = torch.nn.functional.normalize(torch.randn(8, 128), dim=1)
        loss = loss_fn(z1, z2)
        assert loss.ndim == 0
        assert loss.item() > 0

    def test_loss_symmetric(self):
        loss_fn = NTXentLoss(temperature=0.5)
        z1 = torch.nn.functional.normalize(torch.randn(8, 128), dim=1)
        z2 = torch.nn.functional.normalize(torch.randn(8, 128), dim=1)
        loss_12 = loss_fn(z1, z2)
        loss_21 = loss_fn(z2, z1)
        torch.testing.assert_close(loss_12, loss_21, atol=1e-5, rtol=1e-5)


class TestMoCoV2:
    @pytest.fixture
    def moco_model(self):
        encoder = PointNetEncoder(feature_dim=256)
        proj = ProjectionHead(input_dim=256, hidden_dim=256, output_dim=64)
        return MoCoV2(encoder, proj, queue_size=128, momentum=0.999, temperature=0.07)

    def test_forward_returns_loss_and_metrics(self, moco_model):
        v1 = torch.randn(4, 128, 3)
        v2 = torch.randn(4, 128, 3)
        loss, metrics = moco_model(v1, v2)
        assert loss.ndim == 0
        assert "loss" in metrics
        assert metrics["loss"] > 0

    def test_queue_update(self, moco_model):
        """Queue pointer should advance after forward pass."""
        initial_ptr = moco_model.queue_ptr.item()
        v1 = torch.randn(4, 128, 3)
        v2 = torch.randn(4, 128, 3)
        moco_model(v1, v2)
        new_ptr = moco_model.queue_ptr.item()
        assert new_ptr == (initial_ptr + 4) % moco_model.queue_size

    def test_queue_wraps_around(self, moco_model):
        """Queue should wrap around correctly."""
        v1 = torch.randn(4, 128, 3)
        v2 = torch.randn(4, 128, 3)
        # Fill queue multiple times
        for _ in range(40):  # 40 * 4 = 160 > 128 queue size
            moco_model(v1, v2)
        ptr = moco_model.queue_ptr.item()
        assert 0 <= ptr < moco_model.queue_size

    def test_momentum_update(self, moco_model):
        """Momentum encoder should be updated but not identical to query encoder."""
        # Get initial key encoder params
        k_params_before = [p.clone() for p in moco_model.encoder_k.parameters()]

        # Do a forward pass (triggers momentum update)
        v1 = torch.randn(4, 128, 3)
        v2 = torch.randn(4, 128, 3)
        loss, _ = moco_model(v1, v2)
        loss.backward()

        # Manually update query encoder (simulating optimizer step)
        with torch.no_grad():
            for p in moco_model.encoder_q.parameters():
                if p.grad is not None:
                    p.data -= 0.01 * p.grad

        # Another forward (momentum update happens)
        moco_model(v1, v2)

        # Key encoder should have changed
        k_params_after = list(moco_model.encoder_k.parameters())
        changed = any(
            not torch.equal(before, after)
            for before, after in zip(k_params_before, k_params_after)
        )
        assert changed

    def test_key_encoder_no_gradient(self, moco_model):
        """Key encoder should have requires_grad=False."""
        for param in moco_model.encoder_k.parameters():
            assert not param.requires_grad
        for param in moco_model.proj_k.parameters():
            assert not param.requires_grad

    def test_get_encoder(self, moco_model):
        encoder = moco_model.get_encoder()
        x = torch.randn(2, 128, 3)
        out = encoder(x)
        assert out.shape == (2, 256)

    def test_training_produces_finite_loss(self, moco_model):
        """Training loop should produce finite, non-negative losses."""
        optimizer = torch.optim.SGD(
            [p for p in moco_model.parameters() if p.requires_grad],
            lr=0.01, momentum=0.9,
        )
        v1 = torch.randn(8, 128, 3)
        v2 = torch.randn(8, 128, 3)

        losses = []
        for _ in range(10):
            loss, _ = moco_model(v1, v2)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        # All losses should be finite and non-negative
        assert all(0 <= val < 100 for val in losses)
        # Gradient should flow (loss should change between steps)
        assert len(set(round(val, 6) for val in losses)) > 1


class TestSimCLR:
    def test_forward_returns_loss(self):
        encoder = PointNetEncoder(feature_dim=256)
        proj = ProjectionHead(input_dim=256, hidden_dim=256, output_dim=64)
        model = SimCLR(encoder, proj, temperature=0.5)

        v1 = torch.randn(8, 128, 3)
        v2 = torch.randn(8, 128, 3)
        loss, metrics = model(v1, v2)
        assert loss.ndim == 0
        assert metrics["loss"] > 0

    def test_get_encoder(self):
        encoder = PointNetEncoder(feature_dim=256)
        proj = ProjectionHead(input_dim=256, hidden_dim=256, output_dim=64)
        model = SimCLR(encoder, proj)
        assert model.get_encoder() is encoder
