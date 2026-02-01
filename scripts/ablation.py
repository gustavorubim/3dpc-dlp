"""Augmentation ablation study: systematic evaluation of augmentation choices."""

import copy
import csv
import json
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from pc3d_ssl.data.augmentations import build_augmentation
from pc3d_ssl.data.modelnet40 import ModelNet40Dataset
from pc3d_ssl.eval.linear_probe import LinearProbeEvaluator
from pc3d_ssl.eval.retrieval import RetrievalEvaluator
from pc3d_ssl.models.pointnet import PointNetEncoder
from pc3d_ssl.models.projection_head import ProjectionHead
from pc3d_ssl.ssl.moco import MoCoV2
from pc3d_ssl.utils.config import load_config
from pc3d_ssl.utils.device import get_device, get_recommended_batch_size
from pc3d_ssl.utils.logging import Logger
from pc3d_ssl.utils.reproducibility import set_seed


def pretrain_with_augmentation(
    aug_config: list[dict],
    base_config: dict,
    device: torch.device,
    epochs: int = 50,
) -> torch.nn.Module:
    """Pretrain MoCo with a specific augmentation config and return the encoder."""
    data_cfg = base_config.get("data", {})
    ssl_cfg = base_config.get("ssl", {})
    moco_cfg = ssl_cfg.get("moco", {})
    proj_cfg = base_config.get("projection", {})
    feature_dim = base_config.get("model", {}).get("feature_dim", 1024)

    transform = build_augmentation(aug_config) if aug_config else None

    dataset = ModelNet40Dataset(
        data_dir=data_cfg.get("data_dir", "~/.cache/pc3d_ssl"),
        split="train",
        num_points=data_cfg.get("num_points", 1024),
        transform=transform,
        contrastive=True,
    )

    batch_size = ssl_cfg.get("batch_size", "auto")
    if batch_size == "auto":
        batch_size = get_recommended_batch_size(device)
    batch_size = int(batch_size)

    dataloader = DataLoader(
        dataset, batch_size=batch_size, shuffle=True,
        num_workers=data_cfg.get("num_workers", 4),
        pin_memory=(device.type == "cuda"), drop_last=True,
    )

    encoder = PointNetEncoder(feature_dim=feature_dim)
    proj_head = ProjectionHead(
        input_dim=feature_dim,
        hidden_dim=proj_cfg.get("hidden_dim", 1024),
        output_dim=proj_cfg.get("output_dim", 128),
    )
    model = MoCoV2(
        encoder=encoder, projection_head=proj_head,
        queue_size=moco_cfg.get("queue_size", 4096),
        momentum=moco_cfg.get("momentum_coeff", 0.999),
        temperature=moco_cfg.get("temperature", 0.07),
    ).to(device)

    optimizer = torch.optim.SGD(
        [p for p in model.parameters() if p.requires_grad],
        lr=ssl_cfg.get("lr", 0.03),
        momentum=ssl_cfg.get("momentum", 0.9),
        weight_decay=ssl_cfg.get("weight_decay", 1e-4),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0
        n = 0
        for view1, view2, _ in dataloader:
            view1, view2 = view1.to(device), view2.to(device)
            loss, _ = model(view1, view2)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            n += 1
        scheduler.step()
        if (epoch + 1) % 10 == 0:
            print(f"    Epoch {epoch+1}/{epochs} loss={epoch_loss/max(n,1):.4f}")

    return model.get_encoder()


def evaluate_encoder(
    encoder: torch.nn.Module,
    config: dict,
    device: torch.device,
    label_fractions: list[float] = [0.05, 0.1],
    logger=None,
    log_prefix: str = "ablation",
) -> dict:
    """Evaluate an encoder via linear probe and retrieval."""
    data_cfg = config.get("data", {})
    feature_dim = config.get("model", {}).get("feature_dim", 1024)

    train_dataset = ModelNet40Dataset(
        data_dir=data_cfg.get("data_dir", "~/.cache/pc3d_ssl"),
        split="train", num_points=data_cfg.get("num_points", 1024),
    )
    test_dataset = ModelNet40Dataset(
        data_dir=data_cfg.get("data_dir", "~/.cache/pc3d_ssl"),
        split="test", num_points=data_cfg.get("num_points", 1024),
    )

    results = {}

    # Linear probe
    for frac in label_fractions:
        lp = LinearProbeEvaluator(encoder=copy.deepcopy(encoder), feature_dim=feature_dim, device=device)
        r = lp.evaluate(
            train_dataset, test_dataset, label_fraction=frac, epochs=50, lr=30.0,
            logger=logger, log_prefix=f"{log_prefix}/linear_probe",
        )
        results[f"linear_probe_{frac}"] = r["accuracy"]

    # Retrieval
    ret = RetrievalEvaluator(encoder=encoder, device=device)
    ret_results = ret.evaluate(
        train_dataset, test_dataset, k_values=[1, 5], recall_at_k=[1, 10],
        logger=logger, log_prefix=f"{log_prefix}/retrieval",
    )
    results["knn_1"] = ret_results["knn_accuracy"][1]
    results["recall_10"] = ret_results["recall_at_k"][10]

    return results


def main():
    config = load_config()
    seed = config.get("seed", 42)
    set_seed(seed)

    device_str = config.get("device", "auto")
    device = torch.device(device_str) if device_str != "auto" else get_device()
    print(f"Using device: {device}")

    ablation_cfg = config.get("ablation", {})
    pretrain_epochs = ablation_cfg.get("pretrain_epochs", 50)
    label_fractions = ablation_cfg.get("eval_label_fractions", [0.05, 0.1])

    experiments = ablation_cfg.get("experiments", [])
    if not experiments:
        print("No experiments defined in config. Use configs/augmentation_ablation.yaml")
        return

    results_dir = Path(config.get("results_dir", "results")) / "ablation"
    results_dir.mkdir(parents=True, exist_ok=True)

    log_cfg = config.get("logging", {})
    logger = Logger(
        log_dir=log_cfg.get("log_dir", "runs"),
        experiment_name=log_cfg.get("experiment_name", "ablation"),
        use_wandb=log_cfg.get("use_wandb", False),
        wandb_project=log_cfg.get("wandb_project", "pc3d-ssl"),
        wandb_config=config,
    )

    all_results = []
    for exp in experiments:
        exp_name = exp["name"]
        aug_config = exp.get("augmentations", [])
        print(f"\n=== Experiment: {exp_name} ===")
        print(f"  Augmentations: {[a['name'] for a in aug_config]}")

        set_seed(seed)
        t0 = time.time()
        encoder = pretrain_with_augmentation(aug_config, config, device, epochs=pretrain_epochs)
        pretrain_time = time.time() - t0

        exp_prefix = f"ablation/{exp_name}"
        metrics = evaluate_encoder(encoder, config, device, label_fractions, logger=logger, log_prefix=exp_prefix)
        metrics["experiment"] = exp_name
        metrics["pretrain_time_s"] = pretrain_time
        metrics["augmentations"] = [a["name"] for a in aug_config]
        all_results.append(metrics)

        print(f"  Results: { {k: v for k, v in metrics.items() if isinstance(v, float)} }")

    # Save results as JSON
    json_path = results_dir / "ablation_results.json"
    with open(json_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)

    # Save as CSV
    csv_path = results_dir / "ablation_results.csv"
    if all_results:
        fieldnames = [k for k in all_results[0] if not isinstance(all_results[0][k], list)]
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for r in all_results:
                writer.writerow({k: v for k, v in r.items() if k in fieldnames})

    logger.close()
    print(f"\nAblation results saved to {results_dir}")


if __name__ == "__main__":
    main()
