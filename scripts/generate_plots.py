"""Generate all figures for the final report."""

import json
import sys
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIR = Path(__file__).parent.parent / "results"
FIGURES_DIR = Path(__file__).parent.parent / "figures"
DATA_DIR = Path.home() / ".cache" / "pc3d_ssl" / "modelnet40_hdf5"

FIGURES_DIR.mkdir(exist_ok=True)

# ModelNet40 class names
CLASS_NAMES = [
    "airplane", "bathtub", "bed", "bench", "bookshelf",
    "bottle", "bowl", "car", "chair", "cone",
    "cup", "curtain", "desk", "door", "dresser",
    "flower_pot", "glass_box", "guitar", "keyboard", "lamp",
    "laptop", "mantel", "monitor", "night_stand", "person",
    "piano", "plant", "radio", "range_hood", "sink",
    "sofa", "stairs", "stool", "table", "tent",
    "toilet", "tv_stand", "vase", "wardrobe", "xbox",
]

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.dpi": 150,
    "savefig.dpi": 150,
    "font.family": "sans-serif",
})


def load_json(path):
    with open(path) as f:
        return json.load(f)


# ── Load all results ──
ssl_lp = load_json(RESULTS_DIR / "eval_linear_probe.json")["linear_probe"]
ssl_ft = load_json(RESULTS_DIR / "eval_finetune.json")["finetune"]
scratch_lp = load_json(RESULTS_DIR / "scratch_baseline" / "eval_linear_probe.json")["linear_probe"]
retrieval = load_json(RESULTS_DIR / "eval_retrieval.json")["retrieval"]
robustness = load_json(RESULTS_DIR / "eval_robustness.json")["robustness"]
ablation = load_json(RESULTS_DIR / "ablation" / "ablation_results.json")

fractions = ["0.01", "0.05", "0.1", "0.2", "0.5", "1.0"]
frac_labels = ["1%", "5%", "10%", "20%", "50%", "100%"]
frac_vals = [0.01, 0.05, 0.1, 0.2, 0.5, 1.0]


# ═══════════════════════════════════════════════════════════
# FIGURE 1: Label efficiency curves
# ═══════════════════════════════════════════════════════════
def plot_label_efficiency():
    fig, ax = plt.subplots(figsize=(8, 5))

    ssl_lp_means = [ssl_lp[f]["mean"] * 100 for f in fractions]
    ssl_lp_stds = [ssl_lp[f]["std"] * 100 for f in fractions]
    ssl_ft_means = [ssl_ft[f]["mean"] * 100 for f in fractions]
    ssl_ft_stds = [ssl_ft[f]["std"] * 100 for f in fractions]
    scr_lp_means = [scratch_lp[f]["mean"] * 100 for f in fractions]
    scr_lp_stds = [scratch_lp[f]["std"] * 100 for f in fractions]

    x = np.arange(len(fractions))

    ax.errorbar(x, ssl_ft_means, yerr=ssl_ft_stds, marker="s", capsize=4,
                linewidth=2, label="MoCo v2 → Fine-tune", color="#2196F3")
    ax.errorbar(x, ssl_lp_means, yerr=ssl_lp_stds, marker="o", capsize=4,
                linewidth=2, label="MoCo v2 → Linear probe", color="#4CAF50")
    ax.errorbar(x, scr_lp_means, yerr=scr_lp_stds, marker="^", capsize=4,
                linewidth=2, label="Random init → Linear probe", color="#F44336",
                linestyle="--")

    ax.set_xticks(x)
    ax.set_xticklabels(frac_labels)
    ax.set_xlabel("Label Fraction")
    ax.set_ylabel("Classification Accuracy (%)")
    ax.set_title("Label Efficiency: SSL Pretraining vs. Random Initialization")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    ax.set_ylim(25, 95)

    # Annotate the gap at 10%
    gap_idx = 2  # 10%
    mid = (ssl_lp_means[gap_idx] + scr_lp_means[gap_idx]) / 2
    ax.annotate(
        f"+{ssl_lp_means[gap_idx] - scr_lp_means[gap_idx]:.1f}%",
        xy=(gap_idx + 0.15, mid), fontsize=10, color="#4CAF50", fontweight="bold",
    )

    fig.savefig(FIGURES_DIR / "label_efficiency.png")
    plt.close(fig)
    print("  Saved label_efficiency.png")


# ═══════════════════════════════════════════════════════════
# FIGURE 2: Augmentation ablation bar chart
# ═══════════════════════════════════════════════════════════
def plot_augmentation_ablation():
    names = [a["experiment"] for a in ablation]
    lp10 = [a["linear_probe_0.1"] * 100 for a in ablation]

    # Sort by LP@10%
    order = np.argsort(lp10)[::-1]
    names_sorted = [names[i] for i in order]
    lp10_sorted = [lp10[i] for i in order]

    # Color by category
    singles = {"none", "jitter_only", "scale_only", "translate_only",
               "rotation_z_only", "rotation_so3_only", "dropout_only",
               "subsample_only", "shear_only", "patch_dropout_only"}
    combos = {"combo_scale_jitter", "combo_scale_jitter_translate",
              "P1_conservative", "P2_aggressive"}

    colors = []
    for n in names_sorted:
        if n in combos:
            colors.append("#2196F3")
        elif n in singles:
            colors.append("#4CAF50")
        else:
            colors.append("#FF9800")

    fig, ax = plt.subplots(figsize=(9, 7))
    bars = ax.barh(range(len(names_sorted)), lp10_sorted, color=colors, edgecolor="white")
    ax.set_yticks(range(len(names_sorted)))
    ax.set_yticklabels([n.replace("_", " ") for n in names_sorted], fontsize=9)
    ax.set_xlabel("Linear Probe Accuracy @ 10% Labels (%)")
    ax.set_title("Augmentation Ablation (50 pretrain epochs)")
    ax.invert_yaxis()
    ax.grid(True, axis="x", alpha=0.3)

    # Legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="#4CAF50", label="Single augmentation"),
        Patch(facecolor="#2196F3", label="Combination"),
        Patch(facecolor="#FF9800", label="Magnitude variation"),
    ]
    ax.legend(handles=legend_elements, loc="lower right")

    # Value labels
    for bar, val in zip(bars, lp10_sorted):
        ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2,
                f"{val:.1f}", va="center", fontsize=8)

    fig.savefig(FIGURES_DIR / "augmentation_ablation.png")
    plt.close(fig)
    print("  Saved augmentation_ablation.png")


# ═══════════════════════════════════════════════════════════
# FIGURE 3: Robustness curves
# ═══════════════════════════════════════════════════════════
def plot_robustness():
    fig, axes = plt.subplots(1, 4, figsize=(16, 4), sharey=True)

    clean = robustness["clean"] * 100

    # Gaussian noise
    ax = axes[0]
    sigmas = [0.01, 0.02, 0.05, 0.1]
    accs = [robustness["gaussian_noise"][str(s)] * 100 for s in sigmas]
    ax.plot([0] + sigmas, [clean] + accs, "o-", color="#2196F3", linewidth=2)
    ax.set_xlabel("Noise σ")
    ax.set_title("Gaussian Noise")
    ax.set_ylabel("Accuracy (%)")
    ax.grid(True, alpha=0.3)

    # Point dropout
    ax = axes[1]
    ratios = [0.1, 0.3, 0.5]
    accs = [robustness["point_dropout"][str(r)] * 100 for r in ratios]
    ax.plot([0] + ratios, [clean] + accs, "s-", color="#4CAF50", linewidth=2)
    ax.set_xlabel("Dropout Ratio")
    ax.set_title("Point Dropout")
    ax.grid(True, alpha=0.3)

    # Z-rotation
    ax = axes[2]
    degs = [15, 30, 45, 90, 180]
    accs = [robustness["rotation_z"][str(d)] * 100 for d in degs]
    ax.plot([0] + degs, [clean] + accs, "^-", color="#FF9800", linewidth=2)
    ax.set_xlabel("Rotation (degrees)")
    ax.set_title("Z-axis Rotation")
    ax.grid(True, alpha=0.3)

    # SO(3) rotation
    ax = axes[3]
    accs = [robustness["rotation_so3"][str(d)] * 100 for d in degs]
    ax.plot([0] + degs, [clean] + accs, "D-", color="#F44336", linewidth=2)
    ax.set_xlabel("Rotation (degrees)")
    ax.set_title("SO(3) Rotation")
    ax.grid(True, alpha=0.3)

    fig.suptitle("Robustness to Test-time Corruptions (MoCo v2, Linear Probe)", y=1.02)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "robustness.png")
    plt.close(fig)
    print("  Saved robustness.png")


# ═══════════════════════════════════════════════════════════
# FIGURE 4: Dataset class distribution
# ═══════════════════════════════════════════════════════════
def plot_class_distribution():
    # Load labels from HDF5
    train_labels = []
    test_labels = []
    for i in range(5):
        with h5py.File(DATA_DIR / f"ply_data_train{i}.h5", "r") as f:
            train_labels.append(f["label"][:].flatten())
    for i in range(2):
        with h5py.File(DATA_DIR / f"ply_data_test{i}.h5", "r") as f:
            test_labels.append(f["label"][:].flatten())

    train_labels = np.concatenate(train_labels).astype(int)
    test_labels = np.concatenate(test_labels).astype(int)

    train_counts = np.bincount(train_labels, minlength=40)
    test_counts = np.bincount(test_labels, minlength=40)

    # Sort by train count descending
    order = np.argsort(train_counts)[::-1]

    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(40)
    width = 0.4
    ax.bar(x - width / 2, train_counts[order], width, label="Train", color="#2196F3", alpha=0.85)
    ax.bar(x + width / 2, test_counts[order], width, label="Test", color="#FF9800", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels([CLASS_NAMES[i] for i in order], rotation=75, ha="right", fontsize=8)
    ax.set_ylabel("Number of Samples")
    ax.set_title("ModelNet40 Class Distribution")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "class_distribution.png")
    plt.close(fig)
    print("  Saved class_distribution.png")

    return train_labels, test_labels, train_counts, test_counts


# ═══════════════════════════════════════════════════════════
# FIGURE 5: Example point clouds (3D scatter)
# ═══════════════════════════════════════════════════════════
def plot_example_point_clouds():
    with h5py.File(DATA_DIR / "ply_data_test0.h5", "r") as f:
        points = f["data"][:]
        labels = f["label"][:].flatten().astype(int)

    # Pick one example from a few distinctive classes
    show_classes = [0, 8, 35, 17, 30]  # airplane, chair, toilet, guitar, sofa
    fig = plt.figure(figsize=(15, 3))
    for i, cls_id in enumerate(show_classes):
        idx = np.where(labels == cls_id)[0][0]
        pc = points[idx, :1024, :]  # 1024 points

        ax = fig.add_subplot(1, 5, i + 1, projection="3d")
        ax.scatter(pc[:, 0], pc[:, 1], pc[:, 2], s=1, c=pc[:, 2],
                   cmap="viridis", alpha=0.7)
        ax.set_title(CLASS_NAMES[cls_id], fontsize=11)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_zticks([])
        ax.view_init(elev=20, azim=45)

    fig.suptitle("Example Point Clouds from ModelNet40 (1024 points)", y=1.05)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "example_point_clouds.png")
    plt.close(fig)
    print("  Saved example_point_clouds.png")


# ═══════════════════════════════════════════════════════════
# FIGURE 6: SSL improvement gap chart
# ═══════════════════════════════════════════════════════════
def plot_ssl_improvement():
    fig, ax = plt.subplots(figsize=(8, 5))

    ssl_means = [ssl_lp[f]["mean"] * 100 for f in fractions]
    scr_means = [scratch_lp[f]["mean"] * 100 for f in fractions]
    gaps = [s - r for s, r in zip(ssl_means, scr_means)]

    x = np.arange(len(fractions))
    bars = ax.bar(x, gaps, color="#4CAF50", edgecolor="white", width=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(frac_labels)
    ax.set_xlabel("Label Fraction")
    ax.set_ylabel("Accuracy Improvement (pp)")
    ax.set_title("SSL Pretraining Advantage Over Random Initialization (Linear Probe)")
    ax.grid(True, axis="y", alpha=0.3)

    for bar, val in zip(bars, gaps):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.2,
                f"+{val:.1f}", ha="center", fontsize=10, fontweight="bold")

    fig.savefig(FIGURES_DIR / "ssl_improvement.png")
    plt.close(fig)
    print("  Saved ssl_improvement.png")


# ═══════════════════════════════════════════════════════════
# Run all
# ═══════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("Generating figures...")
    plot_label_efficiency()
    plot_augmentation_ablation()
    plot_robustness()
    plot_class_distribution()
    plot_example_point_clouds()
    plot_ssl_improvement()
    print(f"\nAll figures saved to {FIGURES_DIR}")
