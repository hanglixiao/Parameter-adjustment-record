import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
import numpy as np
import seaborn as sns
import os

matplotlib.rcParams['font.family'] = 'DejaVu Sans'
matplotlib.rcParams['axes.unicode_minus'] = False
plt.style.use('seaborn-v0_8-whitegrid')

os.makedirs('figures', exist_ok=True)

# ============================================================
# Part 1: Ablation Experiments (Tables 1-6) — Loss Function Study
# ============================================================

ablation_best = {
    'Loss Function': ['DICE', 'BCE', 'DICE+BCE', 'Focal', 'Tversky', 'Focal Tversky'],
    # Baseline
    'Baseline_Val_IoU': [66.81, 65.42, 66.03, 63.73, 66.15, 66.48],
    'Baseline_Test_IoU': [67.52, 67.46, 66.79, 65.27, 67.28, 67.49],
    'Baseline_Precision': [80.47, 82.87, 80.94, 80.54, 78.03, 76.76],
    'Baseline_Recall': [81.78, 79.00, 80.05, 78.61, 84.29, 85.70],
    'Baseline_F1': [78.33, 78.51, 77.63, 76.40, 78.20, 78.56],
    # Baseline+FC (best config)
    'FC_Val_IoU': [67.16, 67.43, 67.72, 65.29, 67.43, 67.18],
    'FC_Test_IoU': [68.36, 68.60, 68.89, 65.72, 68.69, 67.92],
    'FC_r': [4, 2, 2, 2, 2, 2],
    'FC_lambda': [0.3, 0.1, 0.1, 0.2, 0.1, 0.2],
    'FC_Precision': [82.53, 82.79, 82.48, 82.78, 78.40, 78.03],
    'FC_Recall': [80.56, 80.47, 81.11, 77.10, 85.52, 85.06],
    'FC_F1': [78.93, 79.40, 79.56, 76.87, 79.67, 78.87],
    # Baseline+Dropout (best config)
    'Dropout_Val_IoU': [66.57, 65.44, 66.47, 64.63, 66.66, 66.46],
    'Dropout_Test_IoU': [67.87, 66.72, 67.10, 66.17, 67.61, 67.63],
    'Dropout_p': [0.5, 0.3, 0.8, 0.3, 0.8, 0.5],
    'Dropout_Precision': [82.13, 83.18, 81.74, 78.10, 76.54, 78.26],
    'Dropout_Recall': [80.95, 77.79, 79.84, 82.28, 86.21, 84.70],
    'Dropout_F1': [78.42, 77.66, 77.78, 77.35, 78.76, 78.60],
    # Proposed (best config)
    'Proposed_Val_IoU': [67.78, 67.55, 68.12, 65.41, 67.49, 67.58],
    'Proposed_Test_IoU': [68.90, 68.62, 69.04, 66.05, 68.86, 68.43],
    'Proposed_r': [4, 2, 2, 2, 2, 2],
    'Proposed_lambda': [0.3, 0.1, 0.1, 0.2, 0.1, 0.2],
    'Proposed_p': [0.5, 0.7, 0.5, 0.6, 0.2, 0.3],
    'Proposed_Precision': [82.50, 81.54, 81.97, 80.75, 79.05, 77.82],
    'Proposed_Recall': [81.45, 82.16, 81.98, 79.54, 84.99, 86.01],
    'Proposed_F1': [79.51, 79.43, 79.81, 77.37, 79.78, 79.52],
}

df_ablation = pd.DataFrame(ablation_best)

# --- Figure 1: Test IoU comparison across loss functions ---
fig, ax = plt.subplots(figsize=(14, 7))
x = np.arange(len(df_ablation['Loss Function']))
width = 0.2

bars1 = ax.bar(x - 1.5*width, df_ablation['Baseline_Test_IoU'], width, label='Baseline', color='#78909C')
bars2 = ax.bar(x - 0.5*width, df_ablation['FC_Test_IoU'], width, label='Baseline+FC', color='#42A5F5')
bars3 = ax.bar(x + 0.5*width, df_ablation['Dropout_Test_IoU'], width, label='Baseline+Dropout', color='#66BB6A')
bars4 = ax.bar(x + 1.5*width, df_ablation['Proposed_Test_IoU'], width, label='Proposed', color='#EF5350')

ax.set_ylabel('Test IoU (%)', fontsize=13)
ax.set_title('Test IoU Comparison Across Loss Functions (Best Config per Method)', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(df_ablation['Loss Function'], fontsize=11)
ax.legend(fontsize=11)
ax.set_ylim(63, 71)

for bars in [bars1, bars2, bars3, bars4]:
    for bar in bars:
        height = bar.get_height()
        ax.annotate(f'{height:.1f}', xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=8)

plt.tight_layout()
plt.savefig('figures/01_test_iou_by_loss_function.png', dpi=150)
plt.close()

# --- Figure 2: Improvement of Proposed over Baseline ---
fig, ax = plt.subplots(figsize=(12, 6))
improvements = df_ablation['Proposed_Test_IoU'] - df_ablation['Baseline_Test_IoU']
fc_improvements = df_ablation['FC_Test_IoU'] - df_ablation['Baseline_Test_IoU']
dropout_improvements = df_ablation['Dropout_Test_IoU'] - df_ablation['Baseline_Test_IoU']

x = np.arange(len(df_ablation['Loss Function']))
width = 0.25

ax.bar(x - width, fc_improvements, width, label='FC only', color='#42A5F5')
ax.bar(x, dropout_improvements, width, label='Dropout only', color='#66BB6A')
ax.bar(x + width, improvements, width, label='Proposed (FC+Dropout)', color='#EF5350')

ax.set_ylabel('Test IoU Improvement (pp)', fontsize=13)
ax.set_title('Test IoU Improvement Over Baseline by Method', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(df_ablation['Loss Function'], fontsize=11)
ax.legend(fontsize=11)
ax.axhline(y=0, color='black', linewidth=0.5)

for i, (fc_imp, do_imp, prop_imp) in enumerate(zip(fc_improvements, dropout_improvements, improvements)):
    ax.annotate(f'+{fc_imp:.2f}', xy=(i - width, fc_imp), xytext=(0, 3),
                textcoords="offset points", ha='center', va='bottom', fontsize=8)
    ax.annotate(f'+{do_imp:.2f}', xy=(i, do_imp), xytext=(0, 3),
                textcoords="offset points", ha='center', va='bottom', fontsize=8)
    ax.annotate(f'+{prop_imp:.2f}', xy=(i + width, prop_imp), xytext=(0, 3),
                textcoords="offset points", ha='center', va='bottom', fontsize=8)

plt.tight_layout()
plt.savefig('figures/02_improvement_over_baseline.png', dpi=150)
plt.close()

# --- Figure 3: Precision vs Recall trade-off ---
fig, ax = plt.subplots(figsize=(10, 8))
markers = {'Baseline': 'o', 'FC': 's', 'Dropout': 'D', 'Proposed': '*'}
colors_map = {'DICE': '#E53935', 'BCE': '#1E88E5', 'DICE+BCE': '#43A047',
              'Focal': '#FB8C00', 'Tversky': '#8E24AA', 'Focal Tversky': '#00ACC1'}

for idx, row in df_ablation.iterrows():
    loss = row['Loss Function']
    c = colors_map[loss]
    ax.scatter(row['Baseline_Recall'], row['Baseline_Precision'], marker='o', c=c, s=80, edgecolors='black', linewidth=0.5)
    ax.scatter(row['FC_Recall'], row['FC_Precision'], marker='s', c=c, s=80, edgecolors='black', linewidth=0.5)
    ax.scatter(row['Dropout_Recall'], row['Dropout_Precision'], marker='D', c=c, s=80, edgecolors='black', linewidth=0.5)
    ax.scatter(row['Proposed_Recall'], row['Proposed_Precision'], marker='*', c=c, s=200, edgecolors='black', linewidth=0.5)

for name, marker in markers.items():
    ax.scatter([], [], marker=marker, c='gray', s=100 if marker != '*' else 200, label=name, edgecolors='black', linewidth=0.5)
for loss, c in colors_map.items():
    ax.scatter([], [], marker='o', c=c, s=80, label=loss, edgecolors='black', linewidth=0.5)

ax.set_xlabel('Recall (%)', fontsize=13)
ax.set_ylabel('Precision (%)', fontsize=13)
ax.set_title('Precision vs Recall Trade-off (All Methods & Loss Functions)', fontsize=14, fontweight='bold')
ax.legend(fontsize=9, ncol=2, loc='lower left')
plt.tight_layout()
plt.savefig('figures/03_precision_recall_tradeoff.png', dpi=150)
plt.close()

# --- Figure 4: Dropout sensitivity analysis (DICE loss) ---
dice_dropout_p = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
dice_dropout_iou = [66.11, 65.59, 65.95, 65.37, 66.57, 66.15, 65.20, 65.78, 65.87]
dice_proposed_p = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
dice_proposed_iou = [66.55, 66.69, 67.32, 67.03, 67.78, 67.27, 67.04, 66.87, 66.89]

bce_dropout_p = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
bce_dropout_iou = [63.23, 64.87, 65.44, 64.10, 63.32, 64.56, 63.65, 64.40, 63.79]
bce_proposed_p = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
bce_proposed_iou = [66.95, 67.12, 66.58, 66.94, 66.98, 67.05, 67.55, 66.94, 67.52]

dicebce_dropout_p = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
dicebce_dropout_iou = [65.24, 65.85, 65.31, 65.81, 66.13, 64.23, 65.82, 66.47, 65.67]
dicebce_proposed_p = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
dicebce_proposed_iou = [67.48, 67.84, 67.95, 67.54, 68.12, 67.80, 67.76, 67.54, 67.74]

fig, axes = plt.subplots(2, 3, figsize=(18, 10))

datasets = [
    ('DICE', dice_dropout_p, dice_dropout_iou, dice_proposed_p, dice_proposed_iou),
    ('BCE', bce_dropout_p, bce_dropout_iou, bce_proposed_p, bce_proposed_iou),
    ('DICE+BCE', dicebce_dropout_p, dicebce_dropout_iou, dicebce_proposed_p, dicebce_proposed_iou),
]

focal_dropout_p = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
focal_dropout_iou = [63.42, 63.29, 64.63, 63.84, 64.27, 63.89, 64.12, 63.32, 63.49]
focal_proposed_p = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
focal_proposed_iou = [62.81, 63.12, 63.94, 61.90, 63.58, 65.41, 64.58, 62.04, 62.72]

tversky_dropout_p = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
tversky_dropout_iou = [66.23, 66.54, 66.38, 66.20, 66.54, 66.29, 65.89, 66.66, 65.18]
tversky_proposed_p = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
tversky_proposed_iou = [67.25, 67.49, 67.41, 67.16, 67.42, 66.74, 66.86, 67.41, 67.03]

ftversky_dropout_p = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
ftversky_dropout_iou = [66.42, 65.78, 66.02, 66.04, 66.46, 66.14, 65.67, 65.38, 65.59]
ftversky_proposed_p = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
ftversky_proposed_iou = [66.90, 67.37, 67.58, 67.31, 67.29, 66.68, 66.99, 66.98, 66.31]

datasets += [
    ('Focal', focal_dropout_p, focal_dropout_iou, focal_proposed_p, focal_proposed_iou),
    ('Tversky', tversky_dropout_p, tversky_dropout_iou, tversky_proposed_p, tversky_proposed_iou),
    ('Focal Tversky', ftversky_dropout_p, ftversky_dropout_iou, ftversky_proposed_p, ftversky_proposed_iou),
]

for idx, (name, dp, di, pp, pi) in enumerate(datasets):
    ax = axes[idx // 3][idx % 3]
    ax.plot(dp, di, 'o-', label='Dropout only', color='#66BB6A', linewidth=2, markersize=6)
    ax.plot(pp, pi, 's-', label='Proposed (FC+Dropout)', color='#EF5350', linewidth=2, markersize=6)
    ax.set_xlabel('Dropout rate (p)', fontsize=11)
    ax.set_ylabel('Validation IoU (%)', fontsize=11)
    ax.set_title(f'{name} Loss', fontsize=12, fontweight='bold')
    ax.legend(fontsize=9)
    ax.set_xticks(dp)

plt.suptitle('Dropout Rate Sensitivity Analysis Across Loss Functions', fontsize=15, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('figures/04_dropout_sensitivity.png', dpi=150, bbox_inches='tight')
plt.close()

# --- Figure 5: F1 Score comparison ---
fig, ax = plt.subplots(figsize=(14, 7))
x = np.arange(len(df_ablation['Loss Function']))
width = 0.2

ax.bar(x - 1.5*width, df_ablation['Baseline_F1'], width, label='Baseline', color='#78909C')
ax.bar(x - 0.5*width, df_ablation['FC_F1'], width, label='Baseline+FC', color='#42A5F5')
ax.bar(x + 0.5*width, df_ablation['Dropout_F1'], width, label='Baseline+Dropout', color='#66BB6A')
ax.bar(x + 1.5*width, df_ablation['Proposed_F1'], width, label='Proposed', color='#EF5350')

ax.set_ylabel('Test F1 (%)', fontsize=13)
ax.set_title('Test F1 Score Comparison Across Loss Functions', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(df_ablation['Loss Function'], fontsize=11)
ax.legend(fontsize=11)
ax.set_ylim(74, 82)

plt.tight_layout()
plt.savefig('figures/05_f1_by_loss_function.png', dpi=150)
plt.close()

# ============================================================
# Part 2: Cross-architecture Experiments (Tables 7-12)
# ============================================================

arch_data = {
    'Architecture': ['FCN-8s', 'SegNet', 'Res-U-Net', 'Att-U-Net', 'U-Net++', 'PSP-Net'],
    'Baseline_Val_IoU': [52.10, 56.84, 64.57, 64.48, 66.87, 66.60],
    'Baseline_Test_IoU': [52.75, 57.75, 66.45, 65.76, 68.18, 67.99],
    'Baseline_Precision': [70.04, 76.62, 82.56, 82.09, 82.17, 82.64],
    'Baseline_Recall': [68.82, 71.21, 78.61, 78.20, 81.08, 79.87],
    'Baseline_F1': [64.80, 71.01, 77.18, 76.39, 78.99, 78.52],
    'FC_Best_Val_IoU': [52.96, 60.56, 65.95, 67.30, 67.63, 68.54],
    'Proposed_Val_IoU': [53.15, 61.92, 66.02, 67.15, 68.19, 68.73],
    'Proposed_Test_IoU': [53.52, 63.53, 67.00, 68.23, 69.13, 70.31],
    'Proposed_Precision': [70.25, 79.56, 81.56, 82.58, 81.31, 81.31],
    'Proposed_Recall': [69.52, 76.72, 79.98, 80.50, 83.01, 84.02],
    'Proposed_F1': [65.68, 75.76, 77.86, 79.01, 79.98, 80.83],
    'Proposed_r': [2, 4, 4, 2, 2, 4],
    'Proposed_lambda': [0.1, 0.1, 0.1, 0.3, 0.2, 0.1],
    'Proposed_p': [0.1, 0.7, 0.1, 0.9, 0.5, 0.3],
}

df_arch = pd.DataFrame(arch_data)

# --- Figure 6: Cross-architecture Test IoU comparison ---
fig, ax = plt.subplots(figsize=(14, 7))
x = np.arange(len(df_arch['Architecture']))
width = 0.3

bars1 = ax.bar(x - width/2, df_arch['Baseline_Test_IoU'], width, label='Baseline', color='#78909C')
bars2 = ax.bar(x + width/2, df_arch['Proposed_Test_IoU'], width, label='Proposed', color='#EF5350')

ax.set_ylabel('Test IoU (%)', fontsize=13)
ax.set_title('Test IoU: Baseline vs Proposed Across Architectures', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(df_arch['Architecture'], fontsize=11)
ax.legend(fontsize=12)
ax.set_ylim(48, 74)

for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax.annotate(f'{height:.2f}', xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.savefig('figures/06_cross_architecture_test_iou.png', dpi=150)
plt.close()

# --- Figure 7: Improvement magnitude across architectures ---
fig, ax = plt.subplots(figsize=(12, 6))
improvements = df_arch['Proposed_Test_IoU'] - df_arch['Baseline_Test_IoU']
colors = ['#EF5350' if imp > 0 else '#42A5F5' for imp in improvements]

bars = ax.bar(df_arch['Architecture'], improvements, color=colors, edgecolor='black', linewidth=0.5)
for bar, imp in zip(bars, improvements):
    height = bar.get_height()
    ax.annotate(f'+{imp:.2f}pp', xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 5), textcoords="offset points", ha='center', va='bottom', fontsize=11, fontweight='bold')

ax.set_ylabel('Test IoU Improvement (pp)', fontsize=13)
ax.set_title('Proposed Method Improvement Over Baseline by Architecture', fontsize=14, fontweight='bold')
ax.axhline(y=0, color='black', linewidth=0.8)
plt.tight_layout()
plt.savefig('figures/07_arch_improvement.png', dpi=150)
plt.close()

# --- Figure 8: Heatmap — best hyperparams by loss function ---
hp_summary = pd.DataFrame({
    'Loss': df_ablation['Loss Function'],
    'Best r': df_ablation['Proposed_r'],
    'Best lambda': df_ablation['Proposed_lambda'],
    'Best p': df_ablation['Proposed_p'],
    'Val IoU': df_ablation['Proposed_Val_IoU'],
    'Test IoU': df_ablation['Proposed_Test_IoU'],
    'F1': df_ablation['Proposed_F1'],
})

fig, ax = plt.subplots(figsize=(10, 5))
heatmap_data = hp_summary[['Val IoU', 'Test IoU', 'F1']].values.T
sns.heatmap(heatmap_data, annot=True, fmt='.2f', cmap='YlOrRd',
            xticklabels=hp_summary['Loss'].values,
            yticklabels=['Val IoU', 'Test IoU', 'F1'],
            ax=ax, linewidths=0.5, cbar_kws={'label': 'Score (%)'})
ax.set_title('Proposed Method Performance Heatmap by Loss Function', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('figures/08_proposed_heatmap.png', dpi=150)
plt.close()

# --- Figure 9: FC rank (r) and lambda analysis ---
# From DICE loss (Table 1): Baseline+FC configs
fc_configs_dice = {
    'r=2, lambda=0.1': 66.54,
    'r=4, lambda=0.1': 66.91,
    'r=4, lambda=0.2': 66.86,
    'r=4, lambda=0.3': 67.16,
}

fc_configs_bce = {
    'r=2, lambda=0.1': 67.43,
    'r=4, lambda=0.1': 66.88,
    'r=2, lambda=0.2': 66.82,
    'r=2, lambda=0.3': 66.95,
}

fc_configs_dicebce = {
    'r=2, lambda=0.1': 67.72,
    'r=4, lambda=0.1': 67.25,
    'r=2, lambda=0.2': 67.30,
    'r=2, lambda=0.3': 67.21,
}

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for ax, (name, data) in zip(axes, [('DICE', fc_configs_dice), ('BCE', fc_configs_bce), ('DICE+BCE', fc_configs_dicebce)]):
    keys = list(data.keys())
    vals = list(data.values())
    colors = ['#EF5350' if v == max(vals) else '#42A5F5' for v in vals]
    bars = ax.bar(keys, vals, color=colors, edgecolor='black', linewidth=0.5)
    ax.set_ylabel('Validation IoU (%)', fontsize=11)
    ax.set_title(f'FC Configs — {name} Loss', fontsize=12, fontweight='bold')
    ax.set_ylim(min(vals) - 0.5, max(vals) + 0.5)
    ax.tick_params(axis='x', rotation=25)
    for bar, v in zip(bars, vals):
        ax.annotate(f'{v:.2f}', xy=(bar.get_x() + bar.get_width() / 2, v),
                    xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=9)

plt.suptitle('Feature Calibration (FC) Hyperparameter Comparison', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('figures/09_fc_hyperparams.png', dpi=150, bbox_inches='tight')
plt.close()

# --- Figure 10: Overall summary radar chart ---
categories = ['Precision', 'Recall', 'F1', 'Val IoU', 'Test IoU']

# Use DICE+BCE loss (best overall) for radar
baseline_vals = [80.94, 80.05, 77.63, 66.03, 66.79]
fc_vals = [82.48, 81.11, 79.56, 67.72, 68.89]
dropout_vals = [81.74, 79.84, 77.78, 66.47, 67.10]
proposed_vals = [81.97, 81.98, 79.81, 68.12, 69.04]

# Normalize to [0,1] range for radar
all_vals = baseline_vals + fc_vals + dropout_vals + proposed_vals
min_v = min(all_vals) - 2
max_v = max(all_vals) + 2

def normalize(vals):
    return [(v - min_v) / (max_v - min_v) for v in vals]

baseline_norm = normalize(baseline_vals)
fc_norm = normalize(fc_vals)
dropout_norm = normalize(dropout_vals)
proposed_norm = normalize(proposed_vals)

angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
angles += angles[:1]

fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))

for vals_norm, label, color in [
    (baseline_norm, 'Baseline', '#78909C'),
    (fc_norm, 'Baseline+FC', '#42A5F5'),
    (dropout_norm, 'Baseline+Dropout', '#66BB6A'),
    (proposed_norm, 'Proposed', '#EF5350'),
]:
    values = vals_norm + vals_norm[:1]
    ax.plot(angles, values, 'o-', linewidth=2, label=label, color=color, markersize=5)
    ax.fill(angles, values, alpha=0.1, color=color)

ax.set_xticks(angles[:-1])
ax.set_xticklabels(categories, fontsize=11)
ax.set_title('DICE+BCE Loss — Method Comparison (Radar)', fontsize=14, fontweight='bold', pad=20)
ax.legend(loc='lower right', bbox_to_anchor=(1.3, 0), fontsize=10)
plt.tight_layout()
plt.savefig('figures/10_radar_dicebce.png', dpi=150, bbox_inches='tight')
plt.close()

print("All 10 figures generated successfully in figures/")
print("\n=== Summary Statistics ===")
print("\n--- Ablation Study (Best Proposed config per loss function) ---")
print(hp_summary.to_string(index=False))

print("\n--- Average improvement of Proposed over Baseline ---")
avg_iou_imp = (df_ablation['Proposed_Test_IoU'] - df_ablation['Baseline_Test_IoU']).mean()
avg_f1_imp = (df_ablation['Proposed_F1'] - df_ablation['Baseline_F1']).mean()
print(f"  Average Test IoU improvement: +{avg_iou_imp:.2f}pp")
print(f"  Average F1 improvement: +{avg_f1_imp:.2f}pp")

print("\n--- Cross-Architecture Results ---")
print(df_arch[['Architecture', 'Baseline_Test_IoU', 'Proposed_Test_IoU']].to_string(index=False))
arch_avg_imp = (df_arch['Proposed_Test_IoU'] - df_arch['Baseline_Test_IoU']).mean()
print(f"\n  Average Test IoU improvement across architectures: +{arch_avg_imp:.2f}pp")

print("\n--- Best Overall Configuration ---")
best_idx = df_ablation['Proposed_Test_IoU'].idxmax()
print(f"  Loss function: {df_ablation.loc[best_idx, 'Loss Function']}")
print(f"  r={df_ablation.loc[best_idx, 'Proposed_r']}, lambda={df_ablation.loc[best_idx, 'Proposed_lambda']}, p={df_ablation.loc[best_idx, 'Proposed_p']}")
print(f"  Test IoU: {df_ablation.loc[best_idx, 'Proposed_Test_IoU']}%")
print(f"  F1: {df_ablation.loc[best_idx, 'Proposed_F1']}%")
