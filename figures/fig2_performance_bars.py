import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# Data
categories = ["Base Zero-Shot", "SFT Only", "SFT + Hard CD", "SFT + CD + Post-process"]
em = [0.0, 76.0, 60.4, 70.0]
ex = [0.0, 83.8, 66.7, 77.4]

x = np.arange(len(categories))
width = 0.32

fig, ax = plt.subplots(figsize=(10, 6), dpi=300)

# Bars
bars_em = ax.bar(x - width/2, em, width, label='Exact Match (EM)', color='#1f77b4', edgecolor='white', linewidth=0.5)
bars_ex = ax.bar(x + width/2, ex, width, label='Execution Accuracy (EX)', color='#ff7f0e', edgecolor='white', linewidth=0.5)

# Value labels on bars
for bar in bars_em:
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2, h + 1.2, f'{h:.1f}%',
            ha='center', va='bottom', fontsize=10, fontweight='bold', color='#1f77b4')

for bar in bars_ex:
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2, h + 1.2, f'{h:.1f}%',
            ha='center', va='bottom', fontsize=10, fontweight='bold', color='#ff7f0e')

# Arrow annotations for the cliff drop between index 1 (SFT Only) and 2 (SFT + Hard CD)
em_arrow_y_top = 76.0 + 5
em_arrow_y_bot = 60.4 + 5
em_arrow_x = (x[1] - width/2 + x[2] - width/2) / 2
ax.annotate('', xy=(em_arrow_x, em_arrow_y_bot), xytext=(em_arrow_x, em_arrow_y_top),
            arrowprops=dict(arrowstyle='->', color='#d62728', lw=2.0))
ax.text(em_arrow_x + 0.12, (em_arrow_y_top + em_arrow_y_bot)/2, '-15.6%',
        ha='left', va='center', fontsize=10, fontweight='bold', color='#d62728',
        bbox=dict(boxstyle='round,pad=0.2', facecolor='#fff0f0', edgecolor='#d62728', alpha=0.85))

# EX arrow: 83.8 -> 66.7, drop of -17.1%
ex_arrow_y_top = 83.8 + 5
ex_arrow_y_bot = 66.7 + 5
ex_arrow_x = (x[1] + width/2 + x[2] + width/2) / 2
ax.annotate('', xy=(ex_arrow_x, ex_arrow_y_bot), xytext=(ex_arrow_x, ex_arrow_y_top),
            arrowprops=dict(arrowstyle='->', color='#d62728', lw=2.0))
ax.text(ex_arrow_x + 0.12, (ex_arrow_y_top + ex_arrow_y_bot)/2, '-17.1%',
        ha='left', va='center', fontsize=10, fontweight='bold', color='#d62728',
        bbox=dict(boxstyle='round,pad=0.2', facecolor='#fff0f0', edgecolor='#d62728', alpha=0.85))

# Axes formatting
ax.set_xticks(x)
ax.set_xticklabels(categories, fontsize=11)
ax.set_ylabel('Accuracy (%)', fontsize=12)
ax.set_ylim(0, 100)
ax.set_yticks(range(0, 101, 10))
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.legend(loc='upper left', fontsize=11, frameon=True)
ax.grid(axis='y', linestyle='--', alpha=0.3)

plt.tight_layout()

cur_dir = Path(__file__).resolve().parent
fig.savefig(cur_dir / 'fig2_performance_bars.pdf', dpi=300, bbox_inches='tight')
fig.savefig(cur_dir / 'fig2_performance_bars.png', dpi=300, bbox_inches='tight')
print(f'Saved to {cur_dir / "fig2_performance_bars.pdf"} and .png')
