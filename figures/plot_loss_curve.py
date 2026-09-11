import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

# --- Data ---
steps = [130, 260, 390, 520, 650, 780, 910, 1040]
train_loss = [1.1231, 0.8500, 0.6500, 0.5500, 0.4800, 0.4500, 0.4300, 0.4147]
eval_loss  = [0.7500, 0.6670, 0.6300, 0.6200, 0.6124, 0.6150, 0.6200, 0.6250]

# --- Style ---
plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 11,
    'axes.labelsize': 13,
    'axes.titlesize': 13,
    'legend.fontsize': 11,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'lines.linewidth': 2.0,
    'lines.markersize': 7,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'text.usetex': False,           # set True if you have LaTeX installed
})

# --- Figure ---
fig, ax = plt.subplots(figsize=(8, 5))

# Training Loss — blue solid
ax.plot(steps, train_loss,
        color='#1f77b4', linestyle='-', marker='o',
        markerfacecolor='white', markeredgewidth=1.8,
        label='Training Loss')

# Evaluation Loss — orange dashed
ax.plot(steps, eval_loss,
        color='#d62728', linestyle='--', marker='s',
        markerfacecolor='white', markeredgewidth=1.8,
        label='Evaluation Loss')

# --- Optimal checkpoint line ---
ax.axvline(x=650, color='gray', linestyle=':', linewidth=1.2, alpha=0.7)

# Annotation
ax.annotate(
    'Optimal Checkpoint (Step 650)\nEval Loss = 0.6124',
    xy=(650, 0.6124),
    xytext=(780, 0.85),
    fontsize=9.5,
    arrowprops=dict(arrowstyle='->', color='gray', lw=1.2),
    bbox=dict(boxstyle='round,pad=0.4', fc='#f9f9f9', ec='gray', alpha=0.9),
    ha='left',
)

# --- Axes ---
ax.set_xlabel('Training Steps')
ax.set_ylabel('Loss')
ax.set_xlim(50, 1120)
ax.set_ylim(0.30, 1.20)

# Hide top & right spines
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# Grid (subtle)
ax.yaxis.grid(True, linestyle='--', alpha=0.3)
ax.set_axisbelow(True)

# Legend
ax.legend(loc='upper right', frameon=True, fancybox=False,
          edgecolor='gray', framealpha=0.9)

plt.tight_layout()

# --- Save ---
out = 'fig1_loss_curve.pdf'
fig.savefig(out, bbox_inches='tight')
fig.savefig(out.replace('.pdf', '.png'), bbox_inches='tight')   # also save PNG for preview
print(f'Saved -> {out} (and .png)')
