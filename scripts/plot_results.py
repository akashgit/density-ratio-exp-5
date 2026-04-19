#!/usr/bin/env python3
"""Plot density ratio validation: NCE logit vs true log density ratio."""

import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.stats import pearsonr, spearmanr, linregress

RESULTS = Path.home() / "density-ratio-exp-5" / "results"
SRC_DATA = Path.home() / "density-ratio-exp-4" / "data"

with open(RESULTS / "scatter_data.json") as f:
    scatter = json.load(f)

nce_logits = np.array(scatter["nce_logits"])
true_ratios = np.array(scatter["true_ratios"])

# Load test data to get model labels
all_test = []
for fn in ["test_math.jsonl", "test_general.jsonl"]:
    with open(SRC_DATA / fn) as f:
        all_test.extend([json.loads(l) for l in f])

with open(SRC_DATA / "test_coding.jsonl") as f:
    all_coding = [json.loads(l) for l in f]
coding_problems = sorted(set(d["problem_id"] for d in all_coding))
test_coding_probs = set(coding_problems[15:])
all_test.extend([d for d in all_coding if d["problem_id"] in test_coding_probs])

# Filter same way as evaluate_nce.py
all_test = [d for d in all_test if not d["trace"].startswith("[ERROR") and d.get("cond_logprob_gemma4") is not None]
labels = np.array([d["model"] for d in all_test])

mask = np.isfinite(true_ratios) & np.isfinite(nce_logits)
r, p = pearsonr(true_ratios[mask], nce_logits[mask])
rho, _ = spearmanr(true_ratios[mask], nce_logits[mask])
slope_res = linregress(true_ratios[mask], nce_logits[mask])
direction = np.mean(
    ((true_ratios[mask] > 0) & (nce_logits[mask] > 0)) |
    ((true_ratios[mask] < 0) & (nce_logits[mask] < 0))
)

fig, ax = plt.subplots(figsize=(10, 8))
qwen_mask = labels == "qwen3"

ax.scatter(true_ratios[qwen_mask & mask], nce_logits[qwen_mask & mask],
           alpha=0.6, s=40, c='#2196F3', label='Qwen3.5-4B traces', edgecolors='white', linewidth=0.5)
ax.scatter(true_ratios[~qwen_mask & mask], nce_logits[~qwen_mask & mask],
           alpha=0.6, s=40, c='#FF5722', label='Gemma-4-E4B-it traces', edgecolors='white', linewidth=0.5)

x_line = np.linspace(true_ratios[mask].min(), true_ratios[mask].max(), 100)
ax.plot(x_line, slope_res.slope * x_line + slope_res.intercept, 'k--', linewidth=2.5,
        label=f'Linear fit (slope={slope_res.slope:.4f})')

lim = max(abs(true_ratios[mask]).max(), abs(nce_logits[mask]).max()) * 1.1
ax.plot([-lim, lim], [-lim, lim], ':', color='green', alpha=0.3, linewidth=1.5,
        label='Perfect estimator (slope=1)')

ax.axhline(0, color='gray', linestyle=':', alpha=0.3)
ax.axvline(0, color='gray', linestyle=':', alpha=0.3)
ax.set_xlabel('True log density ratio:  log p_qwen3(x|y) - log p_gemma4(x|y)', fontsize=12)
ax.set_ylabel('NCE logit:  h(x) - log p_gemma4(x|y)', fontsize=12)
ax.set_title(f'Exp 5: NCE Logit vs True Density Ratio\n'
             f'r={r:.3f}, rho={rho:.3f}, direction={direction:.0%}, slope={slope_res.slope:.4f}, n={mask.sum()}',
             fontsize=13, fontweight='bold')
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(RESULTS / "plot_ratio_validation.png", dpi=200, bbox_inches='tight')
print(f"Saved plot_ratio_validation.png")
print(f"r={r:.4f}, rho={rho:.4f}, direction={direction:.1%}, slope={slope_res.slope:.6f}")
