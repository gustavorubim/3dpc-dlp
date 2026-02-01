"""Full pipeline orchestrator: download → pretrain → evaluate → ablation.

Runs the complete experimental pipeline end-to-end. Each stage can be
skipped via CLI flags if it has already been completed.

Usage:
    # Run everything
    uv run python scripts/run_pipeline.py

    # Skip pretraining (use existing checkpoint)
    uv run python scripts/run_pipeline.py --skip_pretrain

    # Quick validation run (reduced epochs)
    uv run python scripts/run_pipeline.py --quick

    # Override any config value
    uv run python scripts/run_pipeline.py --config configs/default.yaml --ssl.epochs=50
"""

import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from pc3d_ssl.utils.config import load_config
from pc3d_ssl.utils.device import get_device


def run_command(cmd: list[str], description: str) -> bool:
    """Run a command and return True if it succeeds."""
    print(f"\n{'='*60}")
    print(f"  {description}")
    print(f"{'='*60}\n")
    print(f"$ {' '.join(cmd)}\n")

    t0 = time.time()
    result = subprocess.run(cmd, cwd=str(Path(__file__).resolve().parent.parent))
    elapsed = time.time() - t0

    if result.returncode == 0:
        print(f"\n  Completed: {description} ({elapsed:.0f}s)")
    else:
        print(f"\n  FAILED: {description} (exit code {result.returncode})")
    return result.returncode == 0


def find_best_checkpoint(checkpoint_dir: str = "checkpoints") -> str | None:
    """Find the latest checkpoint file."""
    ckpt_dir = Path(checkpoint_dir)
    if not ckpt_dir.exists():
        return None
    checkpoints = sorted(ckpt_dir.glob("checkpoint_*.pt"))
    return str(checkpoints[-1]) if checkpoints else None


def main():
    config = load_config()

    quick = config.get("quick", False)
    skip_pretrain = config.get("skip_pretrain", False)
    skip_eval = config.get("skip_eval", False)
    skip_ablation = config.get("skip_ablation", False)
    config_path = config.get("config", "configs/default.yaml")
    ablation_config_path = config.get("ablation_config", "configs/augmentation_ablation.yaml")

    device = get_device()
    results_dir = Path(config.get("results_dir", "results"))
    results_dir.mkdir(parents=True, exist_ok=True)

    # Quick mode: reduced epochs for validation
    pretrain_epochs = 5 if quick else config.get("ssl", {}).get("epochs", 200)
    ablation_epochs = 5 if quick else 50
    lp_epochs = 10 if quick else 100
    ft_epochs = 10 if quick else 200

    print("PC3D-SSL Full Pipeline")
    print(f"  Device: {device}")
    print(f"  Quick mode: {quick}")
    print(f"  Config: {config_path}")
    print(f"  Results: {results_dir}")

    pipeline_results = {"device": str(device), "quick": quick, "stages": {}}
    ok = True

    # ──────────────────────────────────────────────
    # Stage 1: Download dataset
    # ──────────────────────────────────────────────
    ok = run_command(
        [sys.executable, "-c",
         "from pc3d_ssl.data.download import download_modelnet40; "
         "download_modelnet40(verify_checksum=False)"],
        "Stage 1/5: Download ModelNet40 dataset",
    )
    pipeline_results["stages"]["download"] = "ok" if ok else "failed"
    if not ok:
        print("\nDataset download failed. Aborting pipeline.")
        _save_results(results_dir, pipeline_results)
        return

    # ──────────────────────────────────────────────
    # Stage 2: Pretrain with MoCo v2
    # ──────────────────────────────────────────────
    if skip_pretrain:
        print("\n  Skipping pretraining (--skip_pretrain)")
        pipeline_results["stages"]["pretrain"] = "skipped"
    else:
        ok = run_command(
            [sys.executable, "scripts/pretrain.py",
             "--config", config_path,
             f"--ssl.epochs={pretrain_epochs}"],
            f"Stage 2/5: SSL Pretraining (MoCo v2, {pretrain_epochs} epochs)",
        )
        pipeline_results["stages"]["pretrain"] = "ok" if ok else "failed"
        if not ok:
            print("\nPretraining failed. Continuing to evaluation with random init.")

    checkpoint = find_best_checkpoint(
        config.get("checkpoint", {}).get("save_dir", "checkpoints")
    )

    # ──────────────────────────────────────────────
    # Stage 3: Evaluation (linear probe + finetune + retrieval + robustness)
    # ──────────────────────────────────────────────
    if skip_eval:
        print("\n  Skipping evaluation (--skip_eval)")
        pipeline_results["stages"]["eval"] = "skipped"
    else:
        eval_modes = ["linear_probe", "finetune", "retrieval", "robustness"]
        for mode in eval_modes:
            extra_args = []
            if checkpoint:
                extra_args += [f"--checkpoint.resume={checkpoint}"]
            if mode == "linear_probe":
                extra_args += [f"--linear_probe.epochs={lp_epochs}"]
            if mode == "finetune":
                extra_args += [f"--finetune.epochs={ft_epochs}"]

            ok = run_command(
                [sys.executable, "scripts/evaluate.py",
                 "--config", config_path,
                 f"--mode={mode}",
                 f"--results_dir={results_dir}",
                 *extra_args],
                f"Stage 3/5: Evaluation — {mode}",
            )
            pipeline_results["stages"][f"eval_{mode}"] = "ok" if ok else "failed"

    # ──────────────────────────────────────────────
    # Stage 4: Augmentation ablation
    # ──────────────────────────────────────────────
    if skip_ablation:
        print("\n  Skipping ablation (--skip_ablation)")
        pipeline_results["stages"]["ablation"] = "skipped"
    else:
        ok = run_command(
            [sys.executable, "scripts/ablation.py",
             "--config", ablation_config_path,
             f"--ablation.pretrain_epochs={ablation_epochs}",
             f"--results_dir={results_dir}"],
            f"Stage 4/5: Augmentation Ablation ({ablation_epochs} pretrain epochs each)",
        )
        pipeline_results["stages"]["ablation"] = "ok" if ok else "failed"

    # ──────────────────────────────────────────────
    # Stage 5: Scratch baseline for comparison
    # ──────────────────────────────────────────────
    ok = run_command(
        [sys.executable, "scripts/evaluate.py",
         "--config", config_path,
         "--mode=linear_probe",
         f"--results_dir={results_dir / 'scratch_baseline'}",
         f"--linear_probe.epochs={lp_epochs}"],
        "Stage 5/5: Scratch Baseline (no pretraining)",
    )
    pipeline_results["stages"]["scratch_baseline"] = "ok" if ok else "failed"

    # ──────────────────────────────────────────────
    # Summary
    # ──────────────────────────────────────────────
    _save_results(results_dir, pipeline_results)
    _print_summary(pipeline_results, results_dir)


def _save_results(results_dir: Path, pipeline_results: dict):
    output = results_dir / "pipeline_summary.json"
    with open(output, "w") as f:
        json.dump(pipeline_results, f, indent=2)


def _print_summary(pipeline_results: dict, results_dir: Path):
    print(f"\n{'='*60}")
    print("  Pipeline Summary")
    print(f"{'='*60}")
    for stage, status in pipeline_results["stages"].items():
        icon = "+" if status == "ok" else ("-" if status == "skipped" else "X")
        print(f"  [{icon}] {stage}: {status}")
    print(f"\n  Results directory: {results_dir}")

    # Print evaluation results if they exist
    for eval_file in sorted(results_dir.glob("eval_*.json")):
        print(f"\n  --- {eval_file.name} ---")
        try:
            with open(eval_file) as f:
                data = json.load(f)
            _print_eval_summary(data)
        except Exception:
            pass

    print()


def _print_eval_summary(data: dict):
    if "linear_probe" in data:
        print("  Linear Probe:")
        for frac, vals in data["linear_probe"].items():
            if isinstance(vals, dict) and "mean" in vals:
                print(f"    {float(frac):6.0%} labels: {vals['mean']:.4f} +/- {vals['std']:.4f}")

    if "finetune" in data:
        print("  Fine-tuning:")
        for frac, vals in data["finetune"].items():
            if isinstance(vals, dict) and "mean" in vals:
                print(f"    {float(frac):6.0%} labels: {vals['mean']:.4f} +/- {vals['std']:.4f}")

    if "retrieval" in data:
        ret = data["retrieval"]
        if "knn_accuracy" in ret:
            print(f"  Retrieval: kNN-1={ret['knn_accuracy'].get('1', 'N/A'):.4f}, "
                  f"mAP={ret.get('mAP', 'N/A'):.4f}")

    if "robustness" in data and "summary" in data["robustness"]:
        s = data["robustness"]["summary"]
        print(f"  Robustness: clean={s.get('clean_accuracy', 'N/A'):.4f}, "
              f"noise_drop={s.get('gaussian_noise_mean_drop', 'N/A'):.4f}")


if __name__ == "__main__":
    main()
