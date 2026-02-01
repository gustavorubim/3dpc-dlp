from .pointnet import PointNetEncoder
from .projection_head import ProjectionHead
from .transformer import SetTransformerEncoder


def build_encoder(config: dict):
    """Build encoder from config dict."""
    encoder_type = config.get("model", {}).get("encoder", "pointnet")
    feature_dim = config.get("model", {}).get("feature_dim", 1024)

    if encoder_type == "pointnet":
        pn_cfg = config.get("model", {}).get("pointnet", {})
        return PointNetEncoder(feature_dim=feature_dim, use_tnet=pn_cfg.get("use_tnet", False))
    elif encoder_type == "transformer":
        tf_cfg = config.get("model", {}).get("transformer", {})
        return SetTransformerEncoder(
            feature_dim=feature_dim,
            num_layers=tf_cfg.get("num_layers", 2),
            num_heads=tf_cfg.get("num_heads", 4),
            dim=tf_cfg.get("dim", 256),
            dropout=tf_cfg.get("dropout", 0.0),
        )
    else:
        raise ValueError(f"Unknown encoder type: {encoder_type}")


def build_ssl_model(config: dict, encoder, proj_head, device):
    """Build SSL framework from config."""
    from ..ssl.moco import MoCoV2
    from ..ssl.simclr import SimCLR

    method = config.get("ssl", {}).get("method", "moco")

    if method == "moco":
        moco_cfg = config.get("ssl", {}).get("moco", {})
        model = MoCoV2(
            encoder=encoder,
            projection_head=proj_head,
            queue_size=moco_cfg.get("queue_size", 4096),
            momentum=moco_cfg.get("momentum_coeff", 0.999),
            temperature=moco_cfg.get("temperature", 0.07),
        )
    elif method == "simclr":
        simclr_cfg = config.get("ssl", {}).get("simclr", {})
        model = SimCLR(
            encoder=encoder,
            projection_head=proj_head,
            temperature=simclr_cfg.get("temperature", 0.5),
        )
    else:
        raise ValueError(f"Unknown SSL method: {method}")

    return model.to(device)


__all__ = [
    "PointNetEncoder",
    "ProjectionHead",
    "SetTransformerEncoder",
    "build_encoder",
    "build_ssl_model",
]
