#!/usr/bin/env python
"""Figure 1 with 95% confidence bands, one PNG per panel (6 files: 3 targets x 2 thresholds).

Identical to plot_hits_vs_time_latest.py -- same sources, active sets, colours, distinct-hit
counting and 0.5 s grid -- but each mean curve carries a 95% CI band.

Band = mean +- t(0.975, n-1) * s / sqrt(n), pointwise on the resampling grid, with s the
across-seed sample s.d. (ddof=1) and n the number of seeds (10 everywhere). Pointwise, not
simultaneous: it is the CI of the mean at each wall-clock instant, which is what a reader
compares between methods at a fixed budget.

Outputs: figures/hits_vs_time_ci_<target>_top<pct>pct_300s.{png,pdf}
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

_FIG1 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plot_hits_vs_time_thresholds.py")
_fig1 = {}
exec(compile(open(_FIG1).read().split('os.makedirs("figures"', 1)[0], _FIG1, "exec"), _fig1)
BUDGET, GRID, TARGETS, THRESHOLDS = _fig1["BUDGET"], _fig1["GRID"], _fig1["TARGETS"], _fig1["THRESHOLDS"]
active_mask, curves = _fig1["active_mask"], _fig1["curves"]

LATEST = {
    "ScaleGNN-PE":              "docking_{t}_dock_norm_tiebreak/random",
    "ScaleGNN-PE + Last-Layer": "docking_{t}_dock_norm_tiebreak_last_layer/random",
    "ScaleGNN-PE + LoRA":       "docking_{t}_dock_norm_tiebreak_lora/random",
}
METHODS = [(lbl, LATEST.get(lbl, pat), c, ls) for lbl, pat, c, ls in _fig1["METHODS"]]

os.makedirs("figures", exist_ok=True)
for target in TARGETS:
    for frac in THRESHOLDS:
        pct = int(round(frac * 100))
        active, nact = active_mask(target, frac)
        fig, ax = plt.subplots(figsize=(7.0, 5.2))
        for label, pat, colour, ls in METHODS:
            C = curves(pat, target, active)
            if C is None:
                print(f"  [skip] {label}")
                continue
            n = len(C)
            m = C.mean(axis=0)
            half = stats.t.ppf(0.975, n - 1) * C.std(axis=0, ddof=1) / np.sqrt(n)
            ax.fill_between(GRID, m - half, m + half, color=colour, alpha=0.11, lw=0, zorder=2)
            ax.plot(GRID, m, color=colour, lw=2.0, ls=ls, label=f"{label} (n={n})", zorder=3)
        ax.set_xlabel("wall-clock time (s)")
        ax.set_ylabel(f"distinct top-{pct}% molecules found")
        ax.set_title(f"{target}, top-{pct}%", fontsize=11)
        ax.set_xlim(0, BUDGET)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", color="#EDEDED", lw=0.8, zorder=0)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.legend(frameon=False, fontsize=8.5, loc="upper left")
        fig.tight_layout()
        stem = f"figures/hits_vs_time_ci_{target}_top{pct:02d}pct_300s"
        for ext in ("png", "pdf"):
            fig.savefig(f"{stem}.{ext}", dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"wrote {stem}.png")
