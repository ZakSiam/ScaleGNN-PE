#!/usr/bin/env python
"""Summarise the within-cluster pick control (scripts/run_docking_tiebreak.py).

Per target x policy: distinct top-1% / top-5% hits found within the 300 s Figure 1 window (mean +- std over
seeds), distinct clusters queried, and paired seed-wise differences vs `first`. Rounds
0..pretrain_steps are uniform exploration and identical across policies (same RNG stream),
so differences come from the selection rounds only.
"""
import argparse, glob, json, os
import numpy as np
import pyarrow.parquet as pq
from scipy.stats import wilcoxon

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUDGET = 300.0   # Figure 1 window: only rounds completed within 300 s wall-clock count
TARGETS = ("3CLPro", "rtcb", "6T2W")
POLICIES = ("first", "random", "random_cluster")


# Published Figure 1 runs per variant; they used `first`, so they fill in `first` seeds not rerun.
PUBLISHED = {"none": "fullntk", "last_layer": "peft_lastlayer", "lora": "peft_lora"}


def _actions_in_budget(d):
    e = d["exp_results"]
    a = np.asarray(e["actions"], np.int64)
    el = np.asarray(e.get("elapsed") or e.get("elapsed_sec"), float)
    return a[el <= BUDGET]


def load(target, policy, peft="none"):
    out = {}
    suffix = "" if peft == "none" else f"_{peft}"
    for f in glob.glob(f"{BASE}/results/docking_{target}_dock_norm_tiebreak{suffix}/{policy}/**/*.json", recursive=True):
        d = json.load(open(f))
        out[d["params"]["seed"]] = _actions_in_budget(d)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--peft", default="none", choices=list(PUBLISHED))
    peft = ap.parse_args().peft
    rows = []
    for t in TARGETS:
        y = pq.read_table(f"{BASE}/data/docking/{t}_processed.parquet", columns=["dock"]).column("dock").to_numpy()
        top1 = y >= y.max()                                  # clipped top-1% plateau, as Fig. 1
        top5 = y >= np.quantile(y, 0.95)
        rep_of = np.load(f"{BASE}/results/scan_cache_public/scan_{t}_pivchol_wl2_m1000_fft300_km300.npz")["rep_of"]
        fig1 = {}
        for f in glob.glob(f"{BASE}/results/docking_{t}_dock_norm_timed/{PUBLISHED[peft]}/**/*.json", recursive=True):
            d = json.load(open(f))
            fig1[d["params"]["seed"]] = _actions_in_budget(d)
        res = {p: load(t, p, peft) for p in POLICIES}
        rerun_first = dict(res["first"])
        for seed, a in fig1.items():             # published runs stand in for `first` seeds not rerun
            res["first"].setdefault(seed, a)
        stats = {}
        for p in POLICIES:
            s = {}
            for seed, a in res[p].items():
                u = np.unique(a)
                s[seed] = (top1[u].sum(), top5[u].sum(), len(np.unique(rep_of[a[41:]])))
            stats[p] = s
        print(f"\n== {t} [{PUBLISHED[peft]}]  (n={len(y)}, top-1% plateau={top1.sum()}, top-5%={top5.sum()}) ==")
        print(f"{'policy':16s} {'seeds':>5s} {'top-1% hits':>14s} {'top-5% hits':>14s} {'clusters hit':>14s}")
        for p in POLICIES:
            v = np.array(list(stats[p].values()), float)
            if not len(v):
                continue
            print(f"{p:16s} {len(v):5d} " + " ".join(f"{v[:, k].mean():8.1f} ± {v[:, k].std():4.1f}" for k in range(3)))
            rows.append((t, p, len(v), *[(v[:, k].mean(), v[:, k].std()) for k in range(3)]))
        # (b)-(a): file-order effect; (c)-(a); (b)-(c): bandit cluster choice vs random cluster.
        for p, q in (("random", "first"), ("random_cluster", "first"), ("random", "random_cluster")):
            seeds = sorted(set(stats[p]) & set(stats[q]))
            if len(seeds) < 2:
                continue
            for k, name in ((0, "top-1%"), (1, "top-5%")):
                d = np.array([stats[p][s][k] - stats[q][s][k] for s in seeds], float)
                pv = wilcoxon(d).pvalue if np.any(d) else 1.0
                print(f"  {p} - {q} [{name}]: {d.mean():+.1f} ± {d.std():.1f}  (wins/ties/losses "
                      f"{(d > 0).sum()}/{(d == 0).sum()}/{(d < 0).sum()}, Wilcoxon p={pv:.3g})")
        same = [s for s in rerun_first if s in fig1 and np.array_equal(rerun_first[s], fig1[s])]
        print(f"  rerun `first` reproduces published {PUBLISHED[peft]} actions exactly on "
              f"{len(same)}/{len(rerun_first)} rerun seeds ({len(res['first']) - len(rerun_first)} seeds taken from the published runs)")
    out = "tiebreak_summary.json" if peft == "none" else f"tiebreak_summary_{peft}.json"
    json.dump(rows, open(f"{BASE}/results/{out}", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
