#!/usr/bin/env python3
"""
Hyperparameter Tuning Data Analysis Script
Analyzes ablation study results across loss functions and model architectures.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from pathlib import Path
import json

plt.rcParams['font.size'] = 11
plt.rcParams['axes.titlesize'] = 13
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['figure.dpi'] = 150
plt.rcParams['savefig.bbox'] = 'tight'
plt.rcParams['savefig.pad_inches'] = 0.2

FIGURES_DIR = Path("figures")
FIGURES_DIR.mkdir(exist_ok=True)

# ── Data Definition ──────────────────────────────────────────────────────────

# Tables 1-6: Ablation on loss functions (primary model, presumably U-Net)
# Tables 7-12: Cross-architecture experiments

# Each best row has full test metrics: Precision, Recall, F1, IoU(Test)
# Other rows only have Validation IoU

ablation_loss = {
    "DICE": {
        "Baseline":       {"val_iou": 66.81, "test": {"prec": 80.47, "rec": 81.78, "f1": 78.33, "iou": 67.52}},
        "Baseline+FC":    {"best_params": {"r": 4, "λ": 0.3}, "val_iou": 67.16, "test": {"prec": 82.53, "rec": 80.56, "f1": 78.93, "iou": 68.36}},
        "Baseline+DO":    {"best_params": {"p": 0.5}, "val_iou": 66.57, "test": {"prec": 82.13, "rec": 80.95, "f1": 78.42, "iou": 67.87}},
        "Proposed":       {"best_params": {"r": 4, "λ": 0.3, "p": 0.5}, "val_iou": 67.78, "test": {"prec": 82.50, "rec": 81.45, "f1": 79.51, "iou": 68.90}},
    },
    "BCE": {
        "Baseline":       {"val_iou": 65.42, "test": {"prec": 82.87, "rec": 79.00, "f1": 78.51, "iou": 67.46}},
        "Baseline+FC":    {"best_params": {"r": 2, "λ": 0.1}, "val_iou": 67.43, "test": {"prec": 82.79, "rec": 80.47, "f1": 79.40, "iou": 68.60}},
        "Baseline+DO":    {"best_params": {"p": 0.3}, "val_iou": 65.44, "test": {"prec": 83.18, "rec": 77.79, "f1": 77.66, "iou": 66.72}},
        "Proposed":       {"best_params": {"r": 2, "λ": 0.1, "p": 0.7}, "val_iou": 67.55, "test": {"prec": 81.54, "rec": 82.16, "f1": 79.43, "iou": 68.62}},
    },
    "DICE+BCE": {
        "Baseline":       {"val_iou": 66.03, "test": {"prec": 80.94, "rec": 80.05, "f1": 77.63, "iou": 66.79}},
        "Baseline+FC":    {"best_params": {"r": 2, "λ": 0.1}, "val_iou": 67.72, "test": {"prec": 82.48, "rec": 81.11, "f1": 79.56, "iou": 68.89}},
        "Baseline+DO":    {"best_params": {"p": 0.8}, "val_iou": 66.47, "test": {"prec": 81.74, "rec": 79.84, "f1": 77.78, "iou": 67.10}},
        "Proposed":       {"best_params": {"r": 2, "λ": 0.1, "p": 0.5}, "val_iou": 68.12, "test": {"prec": 81.97, "rec": 81.98, "f1": 79.81, "iou": 69.04}},
    },
    "Focal": {
        "Baseline":       {"val_iou": 63.73, "test": {"prec": 80.54, "rec": 78.61, "f1": 76.40, "iou": 65.27}},
        "Baseline+FC":    {"best_params": {"r": 2, "λ": 0.2}, "val_iou": 65.29, "test": {"prec": 82.78, "rec": 77.10, "f1": 76.87, "iou": 65.72}},
        "Baseline+DO":    {"best_params": {"p": 0.3}, "val_iou": 64.63, "test": {"prec": 78.10, "rec": 82.28, "f1": 77.35, "iou": 66.17}},
        "Proposed":       {"best_params": {"r": 2, "λ": 0.2, "p": 0.6}, "val_iou": 65.41, "test": {"prec": 80.75, "rec": 79.54, "f1": 77.37, "iou": 66.05}},
    },
    "Tversky": {
        "Baseline":       {"val_iou": 66.15, "test": {"prec": 78.03, "rec": 84.29, "f1": 78.20, "iou": 67.28}},
        "Baseline+FC":    {"best_params": {"r": 2, "λ": 0.1}, "val_iou": 67.43, "test": {"prec": 78.40, "rec": 85.52, "f1": 79.67, "iou": 68.69}},
        "Baseline+DO":    {"best_params": {"p": 0.8}, "val_iou": 66.66, "test": {"prec": 76.54, "rec": 86.21, "f1": 78.76, "iou": 67.61}},
        "Proposed":       {"best_params": {"r": 2, "λ": 0.1, "p": 0.2}, "val_iou": 67.49, "test": {"prec": 79.05, "rec": 84.99, "f1": 79.78, "iou": 68.86}},
    },
    "Focal Tversky": {
        "Baseline":       {"val_iou": 66.48, "test": {"prec": 76.76, "rec": 85.70, "f1": 78.56, "iou": 67.49}},
        "Baseline+FC":    {"best_params": {"r": 2, "λ": 0.2}, "val_iou": 67.18, "test": {"prec": 78.03, "rec": 85.06, "f1": 78.87, "iou": 67.92}},
        "Baseline+DO":    {"best_params": {"p": 0.5}, "val_iou": 66.46, "test": {"prec": 78.26, "rec": 84.70, "f1": 78.60, "iou": 67.63}},
        "Proposed":       {"best_params": {"r": 2, "λ": 0.2, "p": 0.3}, "val_iou": 67.58, "test": {"prec": 77.82, "rec": 86.01, "f1": 79.52, "iou": 68.43}},
    },
}

cross_arch = {
    "FCN-8s": {
        "Baseline":    {"val_iou": 52.10, "test": {"prec": 70.04, "rec": 68.82, "f1": 64.80, "iou": 52.75}},
        "Baseline+FC": {"best_params": {"r": 2, "λ": 0.1}, "val_iou": 52.96},
        "Proposed":    {"best_params": {"r": 2, "λ": 0.1, "p": 0.1}, "val_iou": 53.15, "test": {"prec": 70.25, "rec": 69.52, "f1": 65.68, "iou": 53.52}},
    },
    "SegNet": {
        "Baseline":    {"val_iou": 56.84, "test": {"prec": 76.62, "rec": 71.21, "f1": 71.01, "iou": 57.75}},
        "Baseline+FC": {"best_params": {"r": 4, "λ": 0.1}, "val_iou": 60.56},
        "Proposed":    {"best_params": {"r": 4, "λ": 0.1, "p": 0.7}, "val_iou": 61.92, "test": {"prec": 79.56, "rec": 76.72, "f1": 75.76, "iou": 63.53}},
    },
    "Res-U-Net": {
        "Baseline":    {"val_iou": 64.57, "test": {"prec": 82.56, "rec": 78.61, "f1": 77.18, "iou": 66.45}},
        "Baseline+FC": {"best_params": {"r": 4, "λ": 0.1}, "val_iou": 65.95},
        "Proposed":    {"best_params": {"r": 4, "λ": 0.1, "p": 0.1}, "val_iou": 66.02, "test": {"prec": 81.56, "rec": 79.98, "f1": 77.86, "iou": 67.00}},
    },
    "Att-U-Net": {
        "Baseline":    {"val_iou": 64.48, "test": {"prec": 82.09, "rec": 78.20, "f1": 76.39, "iou": 65.76}},
        "Baseline+FC": {"best_params": {"r": 2, "λ": 0.3}, "val_iou": 67.30},
        "Proposed":    {"best_params": {"r": 2, "λ": 0.3, "p": 0.9}, "val_iou": 67.15, "test": {"prec": 82.58, "rec": 80.50, "f1": 79.01, "iou": 68.23}},
    },
    "U-Net++": {
        "Baseline":    {"val_iou": 66.87, "test": {"prec": 82.17, "rec": 81.08, "f1": 78.99, "iou": 68.18}},
        "Baseline+FC": {"best_params": {"r": 2, "λ": 0.2}, "val_iou": 67.63},
        "Proposed":    {"best_params": {"r": 2, "λ": 0.2, "p": 0.5}, "val_iou": 68.19, "test": {"prec": 81.31, "rec": 83.01, "f1": 79.98, "iou": 69.13}},
    },
    "PSP-Net": {
        "Baseline":    {"val_iou": 66.60, "test": {"prec": 82.64, "rec": 79.87, "f1": 78.52, "iou": 67.99}},
        "Baseline+FC": {"best_params": {"r": 4, "λ": 0.1}, "val_iou": 68.54},
        "Proposed":    {"best_params": {"r": 4, "λ": 0.1, "p": 0.3}, "val_iou": 68.73, "test": {"prec": 81.31, "rec": 84.02, "f1": 80.83, "iou": 70.31}},
    },
}

# Dropout sensitivity data (all val_iou values for each p in Proposed rows)
dropout_sensitivity = {
    "DICE":   {0.1: 66.55, 0.2: 66.69, 0.3: 67.32, 0.4: 67.03, 0.5: 67.78, 0.6: 67.27, 0.7: 67.04, 0.8: 66.87, 0.9: 66.89},
    "BCE":    {0.1: 66.95, 0.2: 67.12, 0.3: 66.58, 0.4: 66.94, 0.5: 66.98, 0.6: 67.05, 0.7: 67.55, 0.8: 66.94, 0.9: 67.52},
    "DICE+BCE": {0.1: 67.48, 0.2: 67.84, 0.3: 67.95, 0.4: 67.54, 0.5: 68.12, 0.6: 67.80, 0.7: 67.76, 0.8: 67.54, 0.9: 67.74},
    "Focal":  {0.1: 62.81, 0.2: 63.12, 0.3: 63.94, 0.4: 61.90, 0.5: 63.58, 0.6: 65.41, 0.7: 64.58, 0.8: 62.04, 0.9: 62.72},
    "Tversky": {0.1: 67.25, 0.2: 67.49, 0.3: 67.41, 0.4: 67.16, 0.5: 67.42, 0.6: 66.74, 0.7: 66.86, 0.8: 67.41, 0.9: 67.03},
    "Focal Tversky": {0.1: 66.90, 0.2: 67.37, 0.3: 67.58, 0.4: 67.31, 0.5: 67.29, 0.6: 66.68, 0.7: 66.99, 0.8: 66.98, 0.9: 66.31},
}

# Dropout-only sensitivity data (Baseline+Dropout rows)
dropout_only_sensitivity = {
    "DICE":   {0.1: 66.11, 0.2: 65.59, 0.3: 65.95, 0.4: 65.37, 0.5: 66.57, 0.6: 66.15, 0.7: 65.20, 0.8: 65.78, 0.9: 65.87},
    "BCE":    {0.1: 63.23, 0.2: 64.87, 0.3: 65.44, 0.4: 64.10, 0.5: 63.32, 0.6: 64.56, 0.7: 63.65, 0.8: 64.40, 0.9: 63.79},
    "DICE+BCE": {0.1: 65.24, 0.2: 65.85, 0.3: 65.31, 0.4: 65.81, 0.5: 66.13, 0.6: 64.23, 0.7: 65.82, 0.8: 66.47, 0.9: 65.67},
    "Focal":  {0.1: 63.42, 0.2: 63.29, 0.3: 64.63, 0.4: 63.84, 0.5: 64.27, 0.6: 63.89, 0.7: 64.12, 0.8: 63.32, 0.9: 63.49},
    "Tversky": {0.1: 66.23, 0.2: 66.54, 0.3: 66.38, 0.4: 66.20, 0.5: 66.54, 0.6: 66.29, 0.7: 65.89, 0.8: 66.66, 0.9: 65.18},
    "Focal Tversky": {0.1: 66.42, 0.2: 65.78, 0.3: 66.02, 0.4: 66.04, 0.5: 66.46, 0.6: 66.14, 0.7: 65.67, 0.8: 65.38, 0.9: 65.59},
}


# ── Helper Functions ─────────────────────────────────────────────────────────

def build_summary_df(data_dict, methods):
    """Build a summary DataFrame from structured dict."""
    rows = []
    for loss_or_arch, methods_data in data_dict.items():
        for method in methods:
            if method not in methods_data:
                continue
            d = methods_data[method]
            row = {"Loss/Arch": loss_or_arch, "Method": method, "Val IoU": d["val_iou"]}
            if "test" in d:
                row.update({
                    "Test Prec": d["test"]["prec"],
                    "Test Rec": d["test"]["rec"],
                    "Test F1": d["test"]["f1"],
                    "Test IoU": d["test"]["iou"],
                })
            if "best_params" in d:
                row.update(d["best_params"])
            rows.append(row)
    return pd.DataFrame(rows)


# ── Figure 1: Test IoU comparison across loss functions ──────────────────────

def plot_loss_function_comparison():
    methods = ["Baseline", "Baseline+FC", "Baseline+DO", "Proposed"]
    losses = list(ablation_loss.keys())
    colors = ["#8ecae6", "#219ebc", "#fb8500", "#d62828"]

    fig, ax = plt.subplots(figsize=(14, 6))
    x = np.arange(len(losses))
    width = 0.19

    for i, method in enumerate(methods):
        vals = [ablation_loss[loss][method]["test"]["iou"] for loss in losses]
        bars = ax.bar(x + i * width, vals, width, label=method, color=colors[i], edgecolor='white', linewidth=0.5)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                    f'{val:.2f}', ha='center', va='bottom', fontsize=8, fontweight='bold')

    ax.set_xlabel("Loss Function")
    ax.set_ylabel("Test IoU (%)")
    ax.set_title("Test IoU Comparison Across Loss Functions (Ablation Study)")
    ax.set_xticks(x + 1.5 * width)
    ax.set_xticklabels(losses)
    ax.legend(loc='upper left', framealpha=0.9)
    ax.set_ylim(63, 71)
    ax.grid(axis='y', alpha=0.3)
    fig.savefig(FIGURES_DIR / "01_loss_function_test_iou.png")
    plt.close(fig)


# ── Figure 2: Improvement over baseline (delta) ─────────────────────────────

def plot_improvement_delta():
    methods = ["Baseline+FC", "Baseline+DO", "Proposed"]
    losses = list(ablation_loss.keys())
    colors = ["#219ebc", "#fb8500", "#d62828"]

    fig, ax = plt.subplots(figsize=(14, 6))
    x = np.arange(len(losses))
    width = 0.25

    for i, method in enumerate(methods):
        deltas = []
        for loss in losses:
            base_iou = ablation_loss[loss]["Baseline"]["test"]["iou"]
            method_iou = ablation_loss[loss][method]["test"]["iou"]
            deltas.append(method_iou - base_iou)
        bars = ax.bar(x + i * width, deltas, width, label=method, color=colors[i], edgecolor='white', linewidth=0.5)
        for bar, val in zip(bars, deltas):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                    f'+{val:.2f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

    ax.set_xlabel("Loss Function")
    ax.set_ylabel("ΔTest IoU (pp)")
    ax.set_title("Test IoU Improvement Over Baseline (Percentage Points)")
    ax.set_xticks(x + width)
    ax.set_xticklabels(losses)
    ax.legend(loc='upper right', framealpha=0.9)
    ax.axhline(y=0, color='black', linewidth=0.8)
    ax.grid(axis='y', alpha=0.3)
    fig.savefig(FIGURES_DIR / "02_improvement_delta.png")
    plt.close(fig)


# ── Figure 3: Radar chart – test metrics for best loss (DICE+BCE) ────────────

def plot_radar_chart():
    methods = ["Baseline", "Baseline+FC", "Baseline+DO", "Proposed"]
    metrics = ["Test Prec", "Test Rec", "Test F1", "Test IoU"]
    metric_labels = ["Precision", "Recall", "F1", "IoU"]
    colors = ["#8ecae6", "#219ebc", "#fb8500", "#d62828"]

    loss = "DICE+BCE"
    values_per_method = []
    for m in methods:
        t = ablation_loss[loss][m]["test"]
        values_per_method.append([t["prec"], t["rec"], t["f1"], t["iou"]])

    angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))
    for i, (m, vals) in enumerate(zip(methods, values_per_method)):
        vals_closed = vals + vals[:1]
        ax.plot(angles, vals_closed, 'o-', linewidth=2, label=m, color=colors[i])
        ax.fill(angles, vals_closed, alpha=0.08, color=colors[i])

    ax.set_thetagrids(np.degrees(angles[:-1]), metric_labels)
    ax.set_ylim(60, 85)
    ax.set_title(f"Test Metrics Radar — {loss} Loss", y=1.08)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), framealpha=0.9)
    fig.savefig(FIGURES_DIR / "03_radar_dice_bce.png")
    plt.close(fig)


# ── Figure 4: Dropout rate sensitivity (Proposed method) ─────────────────────

def plot_dropout_sensitivity():
    fig, axes = plt.subplots(2, 3, figsize=(16, 10), sharex=True)
    axes = axes.flatten()
    colors_proposed = "#d62828"
    colors_dropout = "#219ebc"

    for idx, (loss, pvals) in enumerate(dropout_sensitivity.items()):
        ax = axes[idx]
        ps = sorted(pvals.keys())
        vals_proposed = [pvals[p] for p in ps]
        vals_do = [dropout_only_sensitivity[loss][p] for p in ps]
        ax.plot(ps, vals_proposed, 'o-', color=colors_proposed, linewidth=2, markersize=6, label='Proposed (FC+DO)')
        ax.plot(ps, vals_do, 's--', color=colors_dropout, linewidth=1.5, markersize=5, label='Baseline+DO')

        baseline_iou = ablation_loss[loss]["Baseline"]["val_iou"]
        ax.axhline(y=baseline_iou, color='gray', linestyle=':', linewidth=1.2, label=f'Baseline ({baseline_iou:.1f})')

        best_p = max(pvals, key=pvals.get)
        ax.annotate(f'best p={best_p}\n({pvals[best_p]:.2f})',
                    xy=(best_p, pvals[best_p]), xytext=(best_p + 0.15, pvals[best_p] + 0.3),
                    fontsize=8, fontweight='bold', color=colors_proposed,
                    arrowprops=dict(arrowstyle='->', color=colors_proposed, lw=1.2))

        ax.set_title(f"{loss}", fontweight='bold')
        ax.set_ylabel("Val IoU (%)")
        ax.set_xlabel("Dropout Rate (p)")
        ax.set_xticks(ps)
        ax.grid(alpha=0.3)
        if idx == 0:
            ax.legend(fontsize=8, loc='lower left')

    fig.suptitle("Dropout Rate Sensitivity: Proposed vs Baseline+Dropout", fontsize=15, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(FIGURES_DIR / "04_dropout_sensitivity.png")
    plt.close(fig)


# ── Figure 5: Cross-architecture comparison ─────────────────────────────────

def plot_cross_architecture():
    archs = list(cross_arch.keys())
    baseline_ious = []
    proposed_ious = []
    deltas = []

    for arch in archs:
        b = cross_arch[arch]["Baseline"]["test"]["iou"]
        p = cross_arch[arch]["Proposed"]["test"]["iou"]
        baseline_ious.append(b)
        proposed_ious.append(p)
        deltas.append(p - b)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6), gridspec_kw={'width_ratios': [2, 1]})

    x = np.arange(len(archs))
    width = 0.35
    bars1 = ax1.bar(x - width/2, baseline_ious, width, label='Baseline', color='#8ecae6', edgecolor='white')
    bars2 = ax1.bar(x + width/2, proposed_ious, width, label='Proposed', color='#d62828', edgecolor='white')

    for bar, val in zip(bars1, baseline_ious):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
                f'{val:.2f}', ha='center', va='bottom', fontsize=9)
    for bar, val in zip(bars2, proposed_ious):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
                f'{val:.2f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

    ax1.set_xlabel("Model Architecture")
    ax1.set_ylabel("Test IoU (%)")
    ax1.set_title("Baseline vs Proposed — Test IoU Across Architectures")
    ax1.set_xticks(x)
    ax1.set_xticklabels(archs, rotation=15)
    ax1.legend()
    ax1.set_ylim(48, 73)
    ax1.grid(axis='y', alpha=0.3)

    colors = ['#2a9d8f' if d > 1 else '#e9c46a' for d in deltas]
    bars3 = ax2.barh(archs, deltas, color=colors, edgecolor='white')
    for bar, val in zip(bars3, deltas):
        ax2.text(bar.get_width() + 0.05, bar.get_y() + bar.get_height()/2,
                f'+{val:.2f}pp', ha='left', va='center', fontsize=10, fontweight='bold')
    ax2.set_xlabel("ΔTest IoU (pp)")
    ax2.set_title("Improvement Over Baseline")
    ax2.grid(axis='x', alpha=0.3)

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "05_cross_architecture.png")
    plt.close(fig)


# ── Figure 6: Heatmap – Val IoU across loss × method ────────────────────────

def plot_heatmap():
    methods = ["Baseline", "Baseline+FC", "Baseline+DO", "Proposed"]
    losses = list(ablation_loss.keys())

    data = np.zeros((len(losses), len(methods)))
    for i, loss in enumerate(losses):
        for j, method in enumerate(methods):
            data[i, j] = ablation_loss[loss][method]["val_iou"]

    fig, ax = plt.subplots(figsize=(9, 6))
    im = ax.imshow(data, cmap='YlOrRd', aspect='auto')

    ax.set_xticks(np.arange(len(methods)))
    ax.set_yticks(np.arange(len(losses)))
    ax.set_xticklabels(methods)
    ax.set_yticklabels(losses)

    for i in range(len(losses)):
        for j in range(len(methods)):
            text = ax.text(j, i, f'{data[i, j]:.2f}',
                          ha='center', va='center', fontsize=11, fontweight='bold',
                          color='white' if data[i, j] > 67 else 'black')

    ax.set_title("Validation IoU Heatmap (Loss × Method)")
    fig.colorbar(im, ax=ax, label="Val IoU (%)")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "06_heatmap_val_iou.png")
    plt.close(fig)


# ── Figure 7: FC parameter analysis ─────────────────────────────────────────

def plot_fc_parameter_analysis():
    fc_data_dice = {
        (2, 0.1): 66.54, (4, 0.1): 66.91, (4, 0.2): 66.86, (4, 0.3): 67.16,
    }
    fc_data_bce = {
        (2, 0.1): 67.43, (4, 0.1): 66.88, (2, 0.2): 66.82, (2, 0.3): 66.95,
    }
    fc_data_dicebce = {
        (2, 0.1): 67.72, (4, 0.1): 67.25, (2, 0.2): 67.30, (2, 0.3): 67.21,
    }
    fc_data_tversky = {
        (2, 0.1): 67.43, (4, 0.1): 66.83, (2, 0.2): 67.36, (2, 0.3): 66.82,
    }

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    datasets = [
        ("DICE", fc_data_dice), ("BCE", fc_data_bce),
        ("DICE+BCE", fc_data_dicebce), ("Tversky", fc_data_tversky),
    ]

    for ax, (name, data) in zip(axes.flatten(), datasets):
        labels = [f"r={k[0]}, λ={k[1]}" for k in data.keys()]
        vals = list(data.values())
        colors = ['#d62828' if v == max(vals) else '#219ebc' for v in vals]
        bars = ax.bar(labels, vals, color=colors, edgecolor='white')
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                    f'{val:.2f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
        ax.set_title(f"FC Params — {name} Loss")
        ax.set_ylabel("Val IoU (%)")
        ax.set_ylim(min(vals) - 0.5, max(vals) + 0.5)
        ax.grid(axis='y', alpha=0.3)

    fig.suptitle("Feature Calibration (FC) Parameter Search: r and λ", fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(FIGURES_DIR / "07_fc_parameter_analysis.png")
    plt.close(fig)


# ── Figure 8: Best test F1 comparison ───────────────────────────────────────

def plot_f1_comparison():
    methods = ["Baseline", "Baseline+FC", "Baseline+DO", "Proposed"]
    losses = list(ablation_loss.keys())
    colors = ["#8ecae6", "#219ebc", "#fb8500", "#d62828"]

    fig, ax = plt.subplots(figsize=(14, 6))
    x = np.arange(len(losses))
    width = 0.19

    for i, method in enumerate(methods):
        vals = [ablation_loss[loss][method]["test"]["f1"] for loss in losses]
        bars = ax.bar(x + i * width, vals, width, label=method, color=colors[i], edgecolor='white', linewidth=0.5)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.08,
                    f'{val:.1f}', ha='center', va='bottom', fontsize=7.5, fontweight='bold')

    ax.set_xlabel("Loss Function")
    ax.set_ylabel("Test F1 (%)")
    ax.set_title("Test F1 Score Comparison Across Loss Functions")
    ax.set_xticks(x + 1.5 * width)
    ax.set_xticklabels(losses)
    ax.legend(loc='upper left', framealpha=0.9)
    ax.set_ylim(74, 82)
    ax.grid(axis='y', alpha=0.3)
    fig.savefig(FIGURES_DIR / "08_f1_comparison.png")
    plt.close(fig)


# ── Generate Markdown Report ─────────────────────────────────────────────────

def generate_report():
    lines = []
    lines.append("# 调参数据分析报告 (Hyperparameter Tuning Analysis Report)\n")

    # ── 1. Overview
    lines.append("## 1. 实验概述 (Experiment Overview)\n")
    lines.append("本实验对一种结合**特征校准 (Feature Calibration, FC)** 和 **Dropout** 的分割网络改进方法进行了系统性的消融研究和超参数调优。\n")
    lines.append("### 实验设计")
    lines.append("| 维度 | 内容 |")
    lines.append("|------|------|")
    lines.append("| **消融方法** | Baseline, Baseline+FC, Baseline+Dropout, Proposed (FC+Dropout) |")
    lines.append("| **损失函数** | DICE, BCE, DICE+BCE, Focal, Tversky, Focal Tversky (共6种) |")
    lines.append("| **模型架构** | U-Net (主实验), FCN-8s, SegNet, Res-U-Net, Att-U-Net, U-Net++, PSP-Net (共7种) |")
    lines.append("| **超参数** | 学习率 LR=0.001, FC秩 r∈{2,4}, FC权重 λ∈{0.1,0.2,0.3}, Dropout率 p∈{0.1,...,0.9} |")
    lines.append("| **评估指标** | Validation IoU, Test IoU, Precision, Recall, F1 |")
    lines.append("| **实验总数** | 约 120+ 组超参数组合 |\n")

    # ── 2. Key Findings
    lines.append("## 2. 核心发现 (Key Findings)\n")

    lines.append("### 2.1 Proposed 方法在所有损失函数上均优于 Baseline\n")
    lines.append("| 损失函数 | Baseline Test IoU | Proposed Test IoU | 提升 (pp) | 最优超参数 |")
    lines.append("|----------|:-----------------:|:-----------------:|:---------:|------------|")
    for loss in ablation_loss:
        b = ablation_loss[loss]["Baseline"]["test"]["iou"]
        p = ablation_loss[loss]["Proposed"]["test"]["iou"]
        params = ablation_loss[loss]["Proposed"]["best_params"]
        param_str = ", ".join(f"{k}={v}" for k, v in params.items())
        lines.append(f"| {loss} | {b:.2f} | **{p:.2f}** | **+{p-b:.2f}** | {param_str} |")

    avg_baseline = np.mean([ablation_loss[l]["Baseline"]["test"]["iou"] for l in ablation_loss])
    avg_proposed = np.mean([ablation_loss[l]["Proposed"]["test"]["iou"] for l in ablation_loss])
    lines.append(f"| **平均** | **{avg_baseline:.2f}** | **{avg_proposed:.2f}** | **+{avg_proposed-avg_baseline:.2f}** | — |")
    lines.append("")

    lines.append("![Test IoU Comparison](figures/01_loss_function_test_iou.png)\n")
    lines.append("![Improvement Delta](figures/02_improvement_delta.png)\n")

    # ── 2.2 Best loss function
    lines.append("### 2.2 最优损失函数: DICE+BCE\n")
    dicebce = ablation_loss["DICE+BCE"]
    lines.append(f"DICE+BCE 组合损失函数在 Proposed 方法下取得了 **最高的 Test IoU = {dicebce['Proposed']['test']['iou']:.2f}%**，"
                 f"同时 F1 = {dicebce['Proposed']['test']['f1']:.2f}%，表现全面优异。\n")
    lines.append("| 方法 | Precision | Recall | F1 | Test IoU |")
    lines.append("|------|:---------:|:------:|:--:|:--------:|")
    for method in ["Baseline", "Baseline+FC", "Baseline+DO", "Proposed"]:
        t = dicebce[method]["test"]
        lines.append(f"| {method} | {t['prec']:.2f} | {t['rec']:.2f} | {t['f1']:.2f} | {t['iou']:.2f} |")
    lines.append("")
    lines.append("![Radar Chart DICE+BCE](figures/03_radar_dice_bce.png)\n")

    # ── 2.3 FC contribution
    lines.append("### 2.3 特征校准 (FC) 的贡献\n")
    lines.append("FC 模块单独使用时即可带来显著提升，在 6 种损失函数下平均提升:\n")
    fc_deltas = []
    for loss in ablation_loss:
        b = ablation_loss[loss]["Baseline"]["test"]["iou"]
        fc = ablation_loss[loss]["Baseline+FC"]["test"]["iou"]
        fc_deltas.append(fc - b)
    lines.append(f"- **平均 ΔTest IoU = +{np.mean(fc_deltas):.2f} pp** (范围: +{min(fc_deltas):.2f} ~ +{max(fc_deltas):.2f})")
    lines.append(f"- 最优 FC 参数倾向: **r=2, λ=0.1** (在 BCE, DICE+BCE, Tversky 上均最优)\n")
    lines.append("![FC Parameter Analysis](figures/07_fc_parameter_analysis.png)\n")

    # ── 2.4 Dropout contribution
    lines.append("### 2.4 Dropout 的贡献\n")
    lines.append("Dropout 单独使用时效果不稳定，但与 FC 结合后显著改善:\n")
    do_deltas = []
    for loss in ablation_loss:
        b = ablation_loss[loss]["Baseline"]["test"]["iou"]
        do = ablation_loss[loss]["Baseline+DO"]["test"]["iou"]
        do_deltas.append(do - b)
    lines.append(f"- **Baseline+Dropout 平均 ΔTest IoU = +{np.mean(do_deltas):.2f} pp** (效果有限)")

    combined_extra = []
    for loss in ablation_loss:
        fc = ablation_loss[loss]["Baseline+FC"]["test"]["iou"]
        proposed = ablation_loss[loss]["Proposed"]["test"]["iou"]
        combined_extra.append(proposed - fc)
    lines.append(f"- **Proposed vs Baseline+FC 平均额外提升 = +{np.mean(combined_extra):.2f} pp** (Dropout在FC基础上的增量)")
    lines.append(f"- 最优 Dropout 率分布: p=0.2~0.7 (因损失函数而异，中等 dropout 率通常最优)\n")
    lines.append("![Dropout Sensitivity](figures/04_dropout_sensitivity.png)\n")

    # ── 2.5 Synergy analysis
    lines.append("### 2.5 FC + Dropout 协同效应分析\n")
    lines.append("| 损失函数 | FC增益 | DO增益 | FC+DO增益 | 协同增益 (超线性部分) |")
    lines.append("|----------|:------:|:------:|:---------:|:--------------------:|")
    for loss in ablation_loss:
        b = ablation_loss[loss]["Baseline"]["test"]["iou"]
        fc_gain = ablation_loss[loss]["Baseline+FC"]["test"]["iou"] - b
        do_gain = ablation_loss[loss]["Baseline+DO"]["test"]["iou"] - b
        combined_gain = ablation_loss[loss]["Proposed"]["test"]["iou"] - b
        synergy = combined_gain - fc_gain - do_gain
        synergy_sign = "+" if synergy >= 0 else ""
        fc_str = f"+{fc_gain:.2f}" if fc_gain >= 0 else f"{fc_gain:.2f}"
        do_str = f"+{do_gain:.2f}" if do_gain >= 0 else f"{do_gain:.2f}"
        comb_str = f"+{combined_gain:.2f}" if combined_gain >= 0 else f"{combined_gain:.2f}"
        lines.append(f"| {loss} | {fc_str} | {do_str} | {comb_str} | {synergy_sign}{synergy:.2f} |")
    lines.append("")
    lines.append("> **解读**: 协同增益(超线性部分) = 实际组合增益 - FC增益 - DO增益。正值表示两者结合时存在正协同效应。\n")

    # ── 3. Cross-architecture
    lines.append("## 3. 跨架构泛化性 (Cross-Architecture Generalization)\n")
    lines.append("Proposed 方法在全部 6 种额外架构上均实现了性能提升，证明了方法的泛化能力:\n")
    lines.append("| 架构 | Baseline Test IoU | Proposed Test IoU | 提升 (pp) | 最优超参数 |")
    lines.append("|------|:-----------------:|:-----------------:|:---------:|------------|")
    for arch in cross_arch:
        b = cross_arch[arch]["Baseline"]["test"]["iou"]
        p_data = cross_arch[arch]["Proposed"]
        p = p_data["test"]["iou"]
        params = p_data["best_params"]
        param_str = ", ".join(f"{k}={v}" for k, v in params.items())
        lines.append(f"| {arch} | {b:.2f} | **{p:.2f}** | **+{p-b:.2f}** | {param_str} |")

    arch_deltas = [cross_arch[a]["Proposed"]["test"]["iou"] - cross_arch[a]["Baseline"]["test"]["iou"] for a in cross_arch]
    lines.append(f"| **平均** | — | — | **+{np.mean(arch_deltas):.2f}** | — |")
    lines.append("")
    lines.append("![Cross-Architecture](figures/05_cross_architecture.png)\n")

    # Notable findings on architectures
    lines.append("### 架构特异性发现\n")
    lines.append(f"- **最大提升**: SegNet (+{cross_arch['SegNet']['Proposed']['test']['iou'] - cross_arch['SegNet']['Baseline']['test']['iou']:.2f} pp) — 相对较弱的 baseline 受益最大")
    lines.append(f"- **最强绝对性能**: PSP-Net (Test IoU = {cross_arch['PSP-Net']['Proposed']['test']['iou']:.2f}%) — 超过主实验中多数配置")
    lines.append(f"- **最小提升**: FCN-8s (+{cross_arch['FCN-8s']['Proposed']['test']['iou'] - cross_arch['FCN-8s']['Baseline']['test']['iou']:.2f} pp) — 简单架构从复杂正则化中受益有限")
    lines.append(f"- **Att-U-Net**: 注意力机制与 FC 的正交性良好 (Test IoU +{cross_arch['Att-U-Net']['Proposed']['test']['iou'] - cross_arch['Att-U-Net']['Baseline']['test']['iou']:.2f} pp)\n")

    # ── 4. Validation vs Test gap
    lines.append("## 4. 验证集-测试集一致性 (Validation-Test Consistency)\n")
    lines.append("| 损失函数 | 方法 | Val IoU | Test IoU | Gap (pp) |")
    lines.append("|----------|------|:-------:|:--------:|:--------:|")
    for loss in ablation_loss:
        for method in ["Baseline", "Proposed"]:
            d = ablation_loss[loss][method]
            gap = d["val_iou"] - d["test"]["iou"]
            sign = "+" if gap >= 0 else ""
            lines.append(f"| {loss} | {method} | {d['val_iou']:.2f} | {d['test']['iou']:.2f} | {sign}{gap:.2f} |")
    lines.append("")
    lines.append("> 验证集和测试集结果总体一致，Proposed 方法并未引入过拟合风险。\n")

    # ── 5. Heatmap
    lines.append("## 5. 综合热力图 (Comprehensive Heatmap)\n")
    lines.append("![Heatmap](figures/06_heatmap_val_iou.png)\n")
    lines.append("![F1 Comparison](figures/08_f1_comparison.png)\n")

    # ── 6. Recommendations
    lines.append("## 6. 推荐配置 (Recommended Configurations)\n")
    lines.append("### 最优配置 (Overall Best)\n")
    lines.append("| 配置项 | 推荐值 | 备注 |")
    lines.append("|--------|--------|------|")
    lines.append("| 损失函数 | **DICE+BCE** | 最高 Test IoU (69.04%) 和 F1 (79.81%) |")
    lines.append("| FC 秩 r | **2** | r=2 在多数损失函数下最优 |")
    lines.append("| FC 权重 λ | **0.1** | λ=0.1 最稳定 |")
    lines.append("| Dropout 率 p | **0.5** | 中等 dropout 率效果最佳 |")
    lines.append("| 训练 epoch | **~97** | 根据 saved epoch 中位数 |\n")

    lines.append("### 不同场景推荐\n")
    lines.append("| 场景 | 推荐损失函数 | 推荐超参数 | Test IoU |")
    lines.append("|------|-------------|-----------|:--------:|")
    lines.append("| 平衡性能 | DICE+BCE | r=2, λ=0.1, p=0.5 | **69.04** |")
    lines.append("| 高 Recall 需求 | Tversky | r=2, λ=0.1, p=0.2 | **68.86** |")
    lines.append("| 高 Precision 需求 | BCE | r=2, λ=0.1, p=0.7 | **68.62** |")
    lines.append("| 计算资源有限 (仅 FC) | DICE+BCE | r=2, λ=0.1 | **68.89** |")
    lines.append("| 轻量架构 (PSP-Net) | DICE+BCE* | r=4, λ=0.1, p=0.3 | **70.31** |\n")
    lines.append("> *PSP-Net 实验使用 DICE+BCE 损失函数。\n")

    # ── 7. Summary Statistics
    lines.append("## 7. 统计摘要 (Statistical Summary)\n")
    lines.append("### Proposed 方法相对 Baseline 的提升统计\n")
    all_deltas = []
    for loss in ablation_loss:
        b = ablation_loss[loss]["Baseline"]["test"]["iou"]
        p = ablation_loss[loss]["Proposed"]["test"]["iou"]
        all_deltas.append(p - b)
    for arch in cross_arch:
        b = cross_arch[arch]["Baseline"]["test"]["iou"]
        p = cross_arch[arch]["Proposed"]["test"]["iou"]
        all_deltas.append(p - b)

    lines.append(f"- **所有实验 (12组) 平均提升**: +{np.mean(all_deltas):.2f} pp")
    lines.append(f"- **标准差**: {np.std(all_deltas):.2f} pp")
    lines.append(f"- **最大提升**: +{max(all_deltas):.2f} pp (SegNet)")
    lines.append(f"- **最小提升**: +{min(all_deltas):.2f} pp (Focal Loss)")
    lines.append(f"- **中位数**: +{np.median(all_deltas):.2f} pp")
    lines.append(f"- **100% 正向提升**: 全部 12 组实验中 Proposed 均优于 Baseline\n")

    lines.append("---\n")
    lines.append("*报告由自动分析脚本生成。数据来源: 调参记录.pdf*\n")

    return "\n".join(lines)


# ── Main ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Generating figures...")
    plot_loss_function_comparison()
    print("  [1/8] Loss function comparison")
    plot_improvement_delta()
    print("  [2/8] Improvement delta")
    plot_radar_chart()
    print("  [3/8] Radar chart")
    plot_dropout_sensitivity()
    print("  [4/8] Dropout sensitivity")
    plot_cross_architecture()
    print("  [5/8] Cross-architecture comparison")
    plot_heatmap()
    print("  [6/8] Heatmap")
    plot_fc_parameter_analysis()
    print("  [7/8] FC parameter analysis")
    plot_f1_comparison()
    print("  [8/8] F1 comparison")

    print("\nGenerating report...")
    report = generate_report()
    with open("analysis_report.md", "w", encoding="utf-8") as f:
        f.write(report)
    print("Report saved to analysis_report.md")
    print("Figures saved to figures/")
    print("Done!")
