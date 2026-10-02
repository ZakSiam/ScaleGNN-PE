#!/usr/bin/env python
"""Figure 1 (hits vs wall-clock, 0-300 s) with the within-cluster pick control (reviewer W1).

Same baselines, active sets, budget and resampling as plot_hits_vs_time_thresholds.py; the
ScaleGNN-PE curve is shown under three pick rules from scripts/run_docking_tiebreak.py:
  first (= published Figure 1), random member, random cluster + random member (control).
The three ScaleGNN-PE variants get a +-1 standard-error band; baselines are drawn recessive.

Outputs: figures/hits_vs_time_tiebreak_top<pct>pct_300s.{png,pdf}  (one row, 3 targets)
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Re-use Figure 1's active_mask / curves / constants without running its plotting loop.
_FIG1 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plot_hits_vs_time_thresholds.py")
_fig1 = {}
exec(compile(open(_FIG1).read().split('os.makedirs("figures"', 1)[0], _FIG1, "exec"), _fig1)
BUDGET, GRID, TARGETS, THRESHOLDS = _fig1["BUDGET"], _fig1["GRID"], _fig1["TARGETS"], _fig1["THRESHOLDS"]
active_mask, curves = _fig1["active_mask"], _fig1["curves"]

BASELINES = [m for m in _fig1["METHODS"] if not m[0].startswith("ScaleGNN-PE")]
POLICIES = [
    ("ScaleGNN-PE, first index (published)", "docking_{t}_dock_norm_tiebreak/first",          "#E45756", "-"),
    ("ScaleGNN-PE, random member",           "docking_{t}_dock_norm_tiebreak/random",         "#E45756", "--"),
    ("Random cluster + random member",       "docking_{t}_dock_norm_tiebreak/random_cluster", "#54A24B", ":"),
]

os.makedirs("figures", exist_ok=True)
for frac in THRESHOLDS:
    pct = int(round(frac * 100))
    fig, axes = plt.subplots(1, len(TARGETS), figsize=(16.5, 5.0))
    for ax, target in zip(axes, TARGETS):
        active, nact = active_mask(target, frac)
        for label, pat, colour, ls in BASELINES:
            C = curves(pat, target, active)
            if C is not None:
                ax.plot(GRID, C.mean(axis=0), color=colour, lw=1.2, ls=ls, alpha=0.55, label=label, zorder=2)
        for label, pat, colour, ls in POLICIES:
            C = curves(pat, target, active)
            if C is None:
                continue
            m, se = C.mean(axis=0), C.std(axis=0, ddof=1) / np.sqrt(len(C))
            ax.fill_between(GRID, m - se, m + se, color=colour, alpha=0.12, lw=0, zorder=3)
            ax.plot(GRID, m, color=colour, lw=2.2, ls=ls, label=f"{label} (n={len(C)})", zorder=4)
        ax.set_title(f"{target}  (top-{pct}% set = {nact:,})", fontsize=11)
        ax.set_xlabel("wall-clock time (s)")
        ax.set_xlim(0, BUDGET)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", color="#EDEDED", lw=0.8, zorder=0)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel(f"distinct top-{pct}% molecules found")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout()
    stem = f"figures/hits_vs_time_tiebreak_top{pct:02d}pct_300s"
    for ext in ("png", "pdf"):
        fig.savefig(f"{stem}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {stem}.png")
