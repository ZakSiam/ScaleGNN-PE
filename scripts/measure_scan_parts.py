#!/usr/bin/env python
"""Time the three components of the pivchol scan-index build separately.

build_scan_indexer(method='pivchol', matfree) = wl_feature_matrix -> pivoted_cholesky_matfree
-> assign_to_reps_matfree. The recorded cache JSONs give only the total, so this splits it
and checks the fresh reps/rep_of against the public cache actually used in the paper.
"""
import argparse, json, os, resource, sys, time

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

import numpy as np
from docking_bandit_env import load_docking_domain
from graph_scan_accel import (wl_feature_matrix, pivoted_cholesky_matfree,
                              assign_to_reps_matfree, pivoted_cholesky_matfree_gpu,
                              assign_to_reps_matfree_gpu, resolve_scan_backend)

ap = argparse.ArgumentParser()
ap.add_argument("--target", default="6T2W")
ap.add_argument("--wl_h", type=int, default=2)
ap.add_argument("--m", type=int, default=1000)
ap.add_argument("--backend", default="cpu", choices=["cpu", "gpu", "auto"])
ap.add_argument("--out", required=True)
a = ap.parse_args()

t = time.time()
graphs, _, fd = load_docking_domain(graph_dir=f"{BASE}/data/graphs/{a.target}",
    target=a.target, objective="dock_norm", num_actions=None, max_shards=None,
    seed=0, normalize_rewards=True)
load_s = time.time() - t
print(f"[scan] {len(graphs)} graphs, load {load_s:.1f}s", flush=True)

t0 = time.time(); X = wl_feature_matrix(graphs, h=a.wl_h, normalize=True); wl_s = time.time() - t0
print(f"[scan] wl_feature_matrix h={a.wl_h}: {wl_s:.2f}s  ({wl_s/60:.2f} min) shape={X.shape} nnz={X.nnz}", flush=True)

bk = resolve_scan_backend(a.backend)
_piv = pivoted_cholesky_matfree_gpu if bk == "gpu" else pivoted_cholesky_matfree
_asg = assign_to_reps_matfree_gpu if bk == "gpu" else assign_to_reps_matfree
print(f"[scan] backend={bk}", flush=True)

t0 = time.time(); reps = _piv(X, m=a.m, unit_diag=True); piv_s = time.time() - t0
print(f"[scan] pivoted_cholesky_matfree m={a.m}: {piv_s:.2f}s  ({piv_s/60:.2f} min) reps={len(reps)}", flush=True)

t0 = time.time(); rep_of = _asg(X, reps, unit_diag=True); asg_s = time.time() - t0
print(f"[scan] assign_to_reps_matfree: {asg_s:.2f}s  ({asg_s/60:.2f} min)", flush=True)

total = wl_s + piv_s + asg_s
pub = f"{BASE}/results/scan_cache_public/scan_{a.target}_pivchol_wl2_m{a.m}_fft300_km300.npz"
match = None
if os.path.exists(pub):
    z = np.load(pub, allow_pickle=True)
    match = bool(np.array_equal(np.asarray(z["reps"]), np.asarray(reps)) and
                 np.array_equal(z["rep_of"], rep_of))
res = dict(target=a.target, backend=bk, n_arms=len(graphs), wl_h=a.wl_h, m=a.m,
           domain_load_seconds=load_s, wl_seconds=wl_s, pivchol_seconds=piv_s,
           assign_seconds=asg_s, total_seconds=total, total_minutes=total/60,
           wl_minutes=wl_s/60, pivchol_minutes=piv_s/60, assign_minutes=asg_s/60,
           peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024.0,
           identical_to_public_cache=match, public_cache=pub)
open(a.out, "w").write(json.dumps(res, indent=2))
print(f"[scan] TOTAL {total:.2f}s = {total/60:.3f} min ; matches public cache: {match}", flush=True)
print(f"[scan] wrote {a.out}", flush=True)
