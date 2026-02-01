"""Tests for encoder and projection head models."""

import torch

from pc3d_ssl.models.pointnet import PointNetEncoder, TNet
from pc3d_ssl.models.projection_head import ProjectionHead
from pc3d_ssl.models.transformer import SetTransformerEncoder


class TestPointNetEncoder:
    def test_output_shape(self):
        model = PointNetEncoder(feature_dim=1024)
        x = torch.randn(4, 1024, 3)
        out = model(x)
        assert out.shape == (4, 1024)

    def test_custom_feature_dim(self):
        model = PointNetEncoder(feature_dim=512)
        x = torch.randn(2, 512, 3)
        out = model(x)
        assert out.shape == (2, 512)

    def test_with_tnet(self):
        model = PointNetEncoder(feature_dim=1024, use_tnet=True)
        x = torch.randn(2, 1024, 3)
        out = model(x)
        assert out.shape == (2, 1024)

    def test_gradient_flow(self):
        model = PointNetEncoder(feature_dim=1024)
        x = torch.randn(2, 1024, 3, requires_grad=True)
        out = model(x)
        loss = out.sum()
        loss.backward()
        assert x.grad is not None
        assert x.grad.shape == x.shape

    def test_variable_num_points(self):
        model = PointNetEncoder(feature_dim=1024)
        for n_points in [256, 512, 1024, 2048]:
            x = torch.randn(2, n_points, 3)
            out = model(x)
            assert out.shape == (2, 1024)

    def test_batch_size_one(self):
        model = PointNetEncoder(feature_dim=1024)
        x = torch.randn(1, 1024, 3)
        out = model(x)
        assert out.shape == (1, 1024)


class TestTNet:
    def test_output_shape(self):
        tnet = TNet(k=3)
        x = torch.randn(4, 1024, 3)
        out = tnet(x)
        assert out.shape == (4, 3, 3)

    def test_initialized_near_identity(self):
        tnet = TNet(k=3)
        x = torch.randn(2, 1024, 3)
        out = tnet(x)
        # Should be close to identity at initialization
        identity = torch.eye(3).unsqueeze(0).expand(2, -1, -1)
        assert torch.allclose(out, identity, atol=0.5)


class TestProjectionHead:
    def test_output_shape(self):
        head = ProjectionHead(input_dim=1024, hidden_dim=1024, output_dim=128)
        x = torch.randn(4, 1024)
        out = head(x)
        assert out.shape == (4, 128)

    def test_l2_normalized(self):
        head = ProjectionHead(input_dim=1024, hidden_dim=1024, output_dim=128)
        x = torch.randn(4, 1024)
        out = head(x)
        norms = torch.norm(out, dim=1)
        torch.testing.assert_close(norms, torch.ones(4), atol=1e-5, rtol=1e-5)

    def test_gradient_flow(self):
        head = ProjectionHead(input_dim=1024, hidden_dim=1024, output_dim=128)
        x = torch.randn(4, 1024, requires_grad=True)
        out = head(x)
        loss = out.sum()
        loss.backward()
        assert x.grad is not None


class TestSetTransformerEncoder:
    def test_output_shape(self):
        model = SetTransformerEncoder(feature_dim=1024, num_layers=2, num_heads=4, dim=256)
        x = torch.randn(4, 1024, 3)
        out = model(x)
        assert out.shape == (4, 1024)

    def test_custom_feature_dim(self):
        model = SetTransformerEncoder(feature_dim=512, num_layers=1, num_heads=4, dim=128)
        x = torch.randn(2, 512, 3)
        out = model(x)
        assert out.shape == (2, 512)

    def test_gradient_flow(self):
        model = SetTransformerEncoder(feature_dim=1024, num_layers=1, num_heads=4, dim=64)
        x = torch.randn(2, 256, 3, requires_grad=True)
        out = model(x)
        loss = out.sum()
        loss.backward()
        assert x.grad is not None

    def test_variable_num_points(self):
        model = SetTransformerEncoder(feature_dim=1024, num_layers=1, num_heads=4, dim=64)
        for n_points in [128, 256, 512]:
            x = torch.randn(2, n_points, 3)
            out = model(x)
            assert out.shape == (2, 1024)

    def test_batch_size_one(self):
        model = SetTransformerEncoder(feature_dim=1024, num_layers=1, num_heads=4, dim=64)
        x = torch.randn(1, 256, 3)
        out = model(x)
        assert out.shape == (1, 1024)


class TestEncoderProjectionPipeline:
    """Test that encoder + projection head work together."""

    def test_pointnet_pipeline(self):
        encoder = PointNetEncoder(feature_dim=1024)
        proj = ProjectionHead(input_dim=1024, hidden_dim=1024, output_dim=128)
        x = torch.randn(4, 1024, 3)
        features = encoder(x)
        embeddings = proj(features)
        assert embeddings.shape == (4, 128)

    def test_transformer_pipeline(self):
        encoder = SetTransformerEncoder(feature_dim=1024, num_layers=1, num_heads=4, dim=64)
        proj = ProjectionHead(input_dim=1024, hidden_dim=1024, output_dim=128)
        x = torch.randn(2, 256, 3)
        features = encoder(x)
        embeddings = proj(features)
        assert embeddings.shape == (2, 128)
