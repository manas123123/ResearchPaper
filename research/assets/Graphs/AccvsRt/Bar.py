import numpy as np
import matplotlib.pyplot as plt
import os

# Data from Data.md
models = ['CNN-GRU-VIT', 'LWM-GRU-VIT', 'LWM-GRU-SWIN', 'CNN-GRU-SWIN', 'CNN-GRU', 'LWM-GRU']
training_acc = [92.16, 90.21, 88.16, 83.72, 51.07, 51.03]
validation_acc = [81.82, 79.58, 78.84, 71.51, 49.55, 45.73]
train_time = [353.21, 353.49, 150.37, 150.63, 0.63, 0.87]
production_time = [30.26, 31.52, 8.36, 8.59, 0.21, 0.35]

save_dir = os.path.dirname(os.path.abspath(__file__))

# --- Bar Graph: Accuracy vs Running Time ---
fig, ax1 = plt.subplots(figsize=(14, 7))

x = np.arange(len(models))
bar_width = 0.2

# Accuracy bars
bars1 = ax1.bar(x - 1.5 * bar_width, training_acc, bar_width, label='Training Accuracy (%)', color='#2196F3', edgecolor='white', linewidth=0.5)
bars2 = ax1.bar(x - 0.5 * bar_width, validation_acc, bar_width, label='Validation Accuracy (%)', color='#4CAF50', edgecolor='white', linewidth=0.5)

# Time bars (on secondary y-axis)
ax2 = ax1.twinx()
bars3 = ax2.bar(x + 0.5 * bar_width, train_time, bar_width, label='Train Time (s)', color='#FF9800', edgecolor='white', linewidth=0.5)
bars4 = ax2.bar(x + 1.5 * bar_width, production_time, bar_width, label='Production Time (s)', color='#F44336', edgecolor='white', linewidth=0.5)

# Labels & formatting
ax1.set_xlabel('Model', fontsize=13, fontweight='bold')
ax1.set_ylabel('Accuracy (%)', fontsize=13, fontweight='bold', color='#1565C0')
ax2.set_ylabel('Time (seconds)', fontsize=13, fontweight='bold', color='#E65100')

ax1.set_xticks(x)
ax1.set_xticklabels(models, fontsize=10, fontweight='bold')
ax1.set_ylim(0, 105)
ax2.set_ylim(0, max(train_time) * 1.2)

ax1.tick_params(axis='y', labelcolor='#1565C0')
ax2.tick_params(axis='y', labelcolor='#E65100')

# Add value labels on bars
for bar in bars1:
    ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
             f'{bar.get_height():.1f}', ha='center', va='bottom', fontsize=7, fontweight='bold')
for bar in bars2:
    ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
             f'{bar.get_height():.1f}', ha='center', va='bottom', fontsize=7, fontweight='bold')
for bar in bars3:
    ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 3,
             f'{bar.get_height():.1f}', ha='center', va='bottom', fontsize=7, fontweight='bold')
for bar in bars4:
    ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 3,
             f'{bar.get_height():.1f}', ha='center', va='bottom', fontsize=7, fontweight='bold')

# Combined legend
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper right', fontsize=9, framealpha=0.9)

plt.title('Accuracy vs Running Time', fontsize=16, fontweight='bold', pad=15)
ax1.grid(axis='y', alpha=0.3, linestyle='--')
plt.tight_layout()

save_path = os.path.join(save_dir, 'accuracy_vs_runtime_bar.png')
plt.savefig(save_path, dpi=300, bbox_inches='tight')
print(f"Saved: {save_path}")
plt.show()
