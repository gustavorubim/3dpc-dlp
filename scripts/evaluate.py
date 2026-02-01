"""Entry point for all evaluation tracks: linear probe, finetune, retrieval, robustness."""

import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from pc3d_ssl.data.modelnet40 import ModelNet40Dataset
from pc3d_ssl.eval.finetune import FinetuneEvaluator
from pc3d_ssl.eval.linear_probe import LinearProbeEvaluator
from pc3d_ssl.eval.retrieval import RetrievalEvaluator
from pc3d_ssl.eval.robustness import RobustnessEvaluator
from pc3d_ssl.models import build_encoder
from pc3d_ssl.utils.checkpoint import load_checkpoint
from pc3d_ssl.utils.config import load_config
from pc3d_ssl.utils.device import get_device
from pc3d_ssl.utils.logging import Logger
from pc3d_ssl.utils.reproducibility import set_seed


def load_pretrained_encoder(config: dict, checkpoint_path: str, device: torch.device):
    """Load encoder weights from an SSL checkpoint."""
    encoder = build_encoder(config)

    if checkpoint_path and Path(checkpoint_path).exists():
        ckpt = load_checkpoint(checkpoint_path, device=device, restore_rng=False)
        state = ckpt["model_state_dict"]
        # Extract encoder weights from MoCo (encoder_q) or SimCLR (encoder)
        encoder_state = {}
        for key, val in state.items():
            if key.startswith("encoder_q."):
                encoder_state[key[len("encoder_q."):]] = val
            elif key.startswith("encoder."):
                encoder_state[key[len("encoder."):]] = val
        if encoder_state:
            encoder.load_state_dict(encoder_state)
            print(f"Loaded pretrained encoder from {checkpoint_path}")
        else:
            print("Warning: no encoder weights found in checkpoint, using random init")
    else:
        print("No checkpoint provided, using random initialization (baseline)")

    return encoder.to(device)


def run_linear_probe(config: dict, encoder, device: torch.device, logger=None) -> dict:
    """Run linear probe at multiple label fractions and seeds."""
    lp_cfg = config.get("linear_probe", {})
    data_cfg = config.get("data", {})
    fractions = lp_cfg.get("label_fractions", [0.01, 0.05, 0.1, 0.2, 0.5, 1.0])
    num_seeds = lp_cfg.get("num_seeds", 3)
    feature_dim = config.get("model", {}).get("feature_dim", 1024)

    train_dataset = ModelNet40Dataset(
        data_dir=data_cfg.get("data_dir", "~/.cache/pc3d_ssl"),
        split="train", num_points=data_cfg.get("num_points", 1024),
    )
    test_dataset = ModelNet40Dataset(
        data_dir=data_cfg.get("data_dir", "~/.cache/pc3d_ssl"),
        split="test", num_points=data_cfg.get("num_points", 1024),
    )

    all_results = {}
    for frac in fractions:
        frac_results = []
        for seed_idx in range(num_seeds):
            seed = 42 + seed_idx
            set_seed(seed)
            evaluator = LinearProbeEvaluator(
                encoder=copy.deepcopy(encoder), feature_dim=feature_dim, device=device
            )
            result = evaluator.evaluate(
                train_dataset, test_dataset,
                label_fraction=frac, seed=seed,
                epochs=lp_cfg.get("epochs", 100),
                lr=lp_cfg.get("lr", 30.0),
                batch_size=lp_cfg.get("batch_size", 256),
                logger=logger,
            )
            frac_results.append(result["accuracy"])
            print(f"  Linear probe | frac={frac:.0%} seed={seed} | acc={result['accuracy']:.4f}")

        all_results[str(frac)] = {
            "mean": float(np.mean(frac_results)),
            "std": float(np.std(frac_results)),
            "runs": frac_results,
        }
        print(f"  Linear probe | frac={frac:.0%} | "
              f"mean={np.mean(frac_results):.4f} +/- {np.std(frac_results):.4f}")

    return all_results


def run_finetune(config: dict, encoder, device: torch.device, logger=None) -> dict:
    """Run fine-tuning at multiple label fractions and seeds."""
    ft_cfg = config.get("finetune", {})
    data_cfg = config.get("data", {})
    fractions = ft_cfg.get("label_fractions", [0.01, 0.05, 0.1, 0.2, 0.5, 1.0])
    num_seeds = ft_cfg.get("num_seeds", 3)
    feature_dim = config.get("model", {}).get("feature_dim", 1024)

    train_dataset = ModelNet40Dataset(
        data_dir=data_cfg.get("data_dir", "~/.cache/pc3d_ssl"),
        split="train", num_points=data_cfg.get("num_points", 1024),
    )
    test_dataset = ModelNet40Dataset(
        data_dir=data_cfg.get("data_dir", "~/.cache/pc3d_ssl"),
        split="test", num_points=data_cfg.get("num_points", 1024),
    )

    all_results = {}
    for frac in fractions:
        frac_results = []
        for seed_idx in range(num_seeds):
            seed = 42 + seed_idx
            set_seed(seed)
            evaluator = FinetuneEvaluator(
                encoder=copy.deepcopy(encoder), feature_dim=feature_dim, device=device
            )
            result = evaluator.evaluate(
                train_dataset, test_dataset,
                label_fraction=frac, seed=seed,
                epochs=ft_cfg.get("epochs", 200),
                lr=ft_cfg.get("lr", 1e-3),
                batch_size=ft_cfg.get("batch_size", 32),
                logger=logger,
            )
            frac_results.append(result["accuracy"])
            print(f"  Finetune | frac={frac:.0%} seed={seed} | acc={result['accuracy']:.4f}")

        all_results[str(frac)] = {
            "mean": float(np.mean(frac_results)),
            "std": float(np.std(frac_results)),
            "runs": frac_results,
        }

    return all_results


def run_retrieval(config: dict, encoder, device: torch.device, logger=None) -> dict:
    """Run retrieval evaluation."""
    ret_cfg = config.get("retrieval", {})
    data_cfg = config.get("data", {})

    train_dataset = ModelNet40Dataset(
        data_dir=data_cfg.get("data_dir", "~/.cache/pc3d_ssl"),
        split="train", num_points=data_cfg.get("num_points", 1024),
    )
    test_dataset = ModelNet40Dataset(
        data_dir=data_cfg.get("data_dir", "~/.cache/pc3d_ssl"),
        split="test", num_points=data_cfg.get("num_points", 1024),
    )

    evaluator = RetrievalEvaluator(encoder=encoder, device=device)
    return evaluator.evaluate(
        train_dataset, test_dataset,
        k_values=ret_cfg.get("k_values", [1, 5, 20]),
        recall_at_k=ret_cfg.get("recall_at_k", [1, 5, 10]),
        logger=logger,
    )


def run_robustness(config: dict, encoder, device: torch.device, logger=None) -> dict:
    """Run robustness evaluation."""
    rob_cfg = config.get("robustness", {})
    data_cfg = config.get("data", {})
    feature_dim = config.get("model", {}).get("feature_dim", 1024)

    test_dataset = ModelNet40Dataset(
        data_dir=data_cfg.get("data_dir", "~/.cache/pc3d_ssl"),
        split="test", num_points=data_cfg.get("num_points", 1024),
    )

    # Need a trained classifier — use linear probe on full data
    train_dataset = ModelNet40Dataset(
        data_dir=data_cfg.get("data_dir", "~/.cache/pc3d_ssl"),
        split="train", num_points=data_cfg.get("num_points", 1024),
    )

    lp = LinearProbeEvaluator(encoder=encoder, feature_dim=feature_dim, device=device)
    lp.evaluate(train_dataset, test_dataset, label_fraction=1.0)

    evaluator = RobustnessEvaluator(
        encoder=encoder, classifier=lp.classifier, device=device
    )
    return evaluator.evaluate(
        test_dataset,
        noise_sigmas=rob_cfg.get("noise_sigmas", [0.01, 0.02, 0.05, 0.1]),
        dropout_ratios=rob_cfg.get("dropout_ratios", [0.1, 0.3, 0.5]),
        rotation_angles=rob_cfg.get("rotation_angles", [15, 30, 45, 90, 180]),
        logger=logger,
    )


def main():
    config = load_config()
    seed = config.get("seed", 42)
    set_seed(seed)

    device_str = config.get("device", "auto")
    device = torch.device(device_str) if device_str != "auto" else get_device()
    print(f"Using device: {device}")

    # Load encoder
    checkpoint_path = config.get("checkpoint", {}).get("resume")
    encoder = load_pretrained_encoder(config, checkpoint_path, device)

    # Determine evaluation mode
    mode = config.get("mode", "all")

    # Logger
    log_cfg = config.get("logging", {})
    logger = Logger(
        log_dir=log_cfg.get("log_dir", "runs"),
        experiment_name=log_cfg.get("experiment_name", f"eval_{mode}"),
        use_wandb=log_cfg.get("use_wandb", False),
        wandb_project=log_cfg.get("wandb_project", "pc3d-ssl"),
        wandb_config=config,
    )

    results = {}
    results_dir = Path(config.get("results_dir", "results"))
    results_dir.mkdir(parents=True, exist_ok=True)

    if mode in ("linear_probe", "all"):
        print("\n=== Linear Probe Evaluation ===")
        results["linear_probe"] = run_linear_probe(config, encoder, device, logger=logger)

    if mode in ("finetune", "all"):
        print("\n=== Fine-tuning Evaluation ===")
        results["finetune"] = run_finetune(config, encoder, device, logger=logger)

    if mode in ("retrieval", "all"):
        print("\n=== Retrieval Evaluation ===")
        results["retrieval"] = run_retrieval(config, encoder, device, logger=logger)

    if mode in ("robustness", "all"):
        print("\n=== Robustness Evaluation ===")
        results["robustness"] = run_robustness(config, encoder, device, logger=logger)

    logger.close()

    # Save results
    output_file = results_dir / f"eval_{mode}.json"
    with open(output_file, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults saved to {output_file}")


if __name__ == "__main__":
    main()
