"""Entry point for SSL pretraining (MoCo v2 or SimCLR)."""

import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

# Add src to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from pc3d_ssl.data.augmentations import build_augmentation
from pc3d_ssl.data.modelnet40 import ModelNet40Dataset
from pc3d_ssl.models.pointnet import PointNetEncoder
from pc3d_ssl.models.projection_head import ProjectionHead
from pc3d_ssl.models.transformer import SetTransformerEncoder
from pc3d_ssl.ssl.moco import MoCoV2
from pc3d_ssl.ssl.simclr import SimCLR
from pc3d_ssl.utils.checkpoint import find_latest_checkpoint, load_checkpoint, save_checkpoint
from pc3d_ssl.utils.config import load_config
from pc3d_ssl.utils.device import get_device, get_recommended_batch_size
from pc3d_ssl.utils.logging import Logger
from pc3d_ssl.utils.reproducibility import set_seed


def build_encoder(config: dict) -> torch.nn.Module:
    """Build encoder from config."""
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


def build_ssl_model(config: dict, encoder, proj_head, device) -> torch.nn.Module:
    """Build SSL framework from config."""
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


def main():
    config = load_config()

    # Setup
    seed = config.get("seed", 42)
    set_seed(seed, deterministic=config.get("deterministic", True))

    device_str = config.get("device", "auto")
    device = torch.device(device_str) if device_str != "auto" else get_device()
    print(f"Using device: {device}")

    # Data
    data_cfg = config.get("data", {})
    aug_cfg = config.get("augmentation", {})
    policy_name = aug_cfg.get("policy", "P1")
    aug_list = aug_cfg.get(policy_name, [])
    transform = build_augmentation(aug_list) if aug_list else None

    dataset = ModelNet40Dataset(
        data_dir=data_cfg.get("data_dir", "~/.cache/pc3d_ssl"),
        split="train",
        num_points=data_cfg.get("num_points", 1024),
        transform=transform,
        contrastive=True,
    )

    ssl_cfg = config.get("ssl", {})
    batch_size = ssl_cfg.get("batch_size", "auto")
    if batch_size == "auto":
        batch_size = get_recommended_batch_size(device)
    batch_size = int(batch_size)

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=data_cfg.get("num_workers", 4),
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )

    # Model
    encoder = build_encoder(config)
    proj_cfg = config.get("projection", {})
    proj_head = ProjectionHead(
        input_dim=config.get("model", {}).get("feature_dim", 1024),
        hidden_dim=proj_cfg.get("hidden_dim", 1024),
        output_dim=proj_cfg.get("output_dim", 128),
    )
    model = build_ssl_model(config, encoder, proj_head, device)

    # Optimizer
    optimizer = torch.optim.SGD(
        [p for p in model.parameters() if p.requires_grad],
        lr=ssl_cfg.get("lr", 0.03),
        momentum=ssl_cfg.get("momentum", 0.9),
        weight_decay=ssl_cfg.get("weight_decay", 1e-4),
    )

    epochs = ssl_cfg.get("epochs", 200)
    warmup_epochs = ssl_cfg.get("warmup_epochs", 10)

    # Cosine LR schedule with warmup
    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return (epoch + 1) / warmup_epochs
        progress = (epoch - warmup_epochs) / max(1, epochs - warmup_epochs)
        return 0.5 * (1.0 + __import__("math").cos(__import__("math").pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # Resume from checkpoint
    start_epoch = 0
    ckpt_cfg = config.get("checkpoint", {})
    resume_path = ckpt_cfg.get("resume")
    if resume_path:
        ckpt = load_checkpoint(resume_path, model, optimizer, device)
        start_epoch = ckpt.get("epoch", 0) + 1
        print(f"Resumed from epoch {start_epoch}")
    else:
        latest = find_latest_checkpoint(ckpt_cfg.get("save_dir", "checkpoints"))
        if latest:
            print(f"Found checkpoint: {latest}")

    # Logger
    log_cfg = config.get("logging", {})
    logger = Logger(
        log_dir=log_cfg.get("log_dir", "runs"),
        experiment_name=log_cfg.get("experiment_name", "pretrain"),
        use_wandb=log_cfg.get("use_wandb", False),
        wandb_project=log_cfg.get("wandb_project", "pc3d-ssl"),
        wandb_config=config,
    )

    # Training loop
    log_interval = log_cfg.get("log_interval", 10)
    save_interval = ckpt_cfg.get("save_interval", 20)
    save_dir = ckpt_cfg.get("save_dir", "checkpoints")

    print(f"Starting pretraining: {epochs} epochs, batch_size={batch_size}")
    print(f"SSL method: {ssl_cfg.get('method', 'moco')}, Augmentation: {policy_name}")

    for epoch in range(start_epoch, epochs):
        model.train()
        epoch_loss = 0.0
        n_batches = 0
        t0 = time.time()

        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{epochs}")
        for batch_idx, (view1, view2, _labels) in enumerate(pbar):
            view1 = view1.to(device)
            view2 = view2.to(device)

            loss, metrics = model(view1, view2)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += metrics["loss"]
            n_batches += 1

            if (batch_idx + 1) % log_interval == 0:
                step = epoch * len(dataloader) + batch_idx
                logger.log_scalar("train/loss", metrics["loss"], step)
                logger.log_scalar("train/lr", optimizer.param_groups[0]["lr"], step)
                pbar.set_postfix(loss=f"{metrics['loss']:.4f}")

        scheduler.step()
        avg_loss = epoch_loss / max(n_batches, 1)
        elapsed = time.time() - t0

        print(f"Epoch {epoch+1}/{epochs} | Loss: {avg_loss:.4f} | "
              f"LR: {optimizer.param_groups[0]['lr']:.6f} | Time: {elapsed:.1f}s")

        logger.log_scalar("epoch/loss", avg_loss, epoch)
        logger.log_scalar("epoch/lr", optimizer.param_groups[0]["lr"], epoch)

        # Save checkpoint
        if (epoch + 1) % save_interval == 0 or epoch == epochs - 1:
            path = save_checkpoint(save_dir, epoch, model, optimizer, config=config)
            print(f"Saved checkpoint: {path}")

    logger.close()
    print("Pretraining complete.")


if __name__ == "__main__":
    main()
