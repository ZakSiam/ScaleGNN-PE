#!/usr/bin/env python
"""GP-UCB with a Tanimoto kernel on Morgan fingerprints, instead of the frozen random-GNN
embeddings used by the Figure 1 GP baselines.

Everything else matches the Figure 1 GP-UCB runs (run_docking_timed.py gp_cmd): beta=2.0,
5 random initial steps, T=300, same noise and seeds, one job per GPU. Only the features
(ECFP4: radius 2, 2048 bits) and the kernel (Tanimoto, since RBF on 2048 standardized bits
is degenerate) change.

Seed 0 of every target runs first so each target's fingerprint cache is built exactly once;
the remaining seeds then reuse it. Resumable.

Outputs: results/docking_<TARGET>_dock_norm_timed_morgan/<baseline>/*.json

    python scripts/run_docking_gp_morgan.py --targets 3CLPro,rtcb,6T2W --seeds 0-9
"""
import argparse, os, glob, json, subprocess, threading, queue, time

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--baseline", type=str, default="gpucb", choices=["gpucb"])
ap.add_argument("--time_budget_sec", type=float, default=0.0,
                help="Stop each run after this much wall-clock (0 = all 300 rounds).")
ap.add_argument("--tag", type=str, default="", help="suffix for the result subdirectory")
ap.add_argument("--targets", type=str, default="3CLPro,rtcb,6T2W")
ap.add_argument("--seeds", type=str, default="0-9")
ap.add_argument("--gpus", type=str, default="0,1,2,3,4,5,6,7")
ap.add_argument("--python", type=str, default="/home/chong/miniconda3/envs/gnnpe/bin/python")
args = ap.parse_args()

def parse_seeds(spec):
    out = []
    for part in filter(None, (p.strip() for p in spec.split(","))):
        a, _, b = part.partition("-")
        out.extend(range(int(a), int(b or a) + 1))
    return out

LOG_DIR = os.path.join(BASE, "results", f".morgan_{args.baseline}{args.tag}_logs")
os.makedirs(LOG_DIR, exist_ok=True)

def result_dir(target):
    sub = args.baseline + (f"_{int(args.time_budget_sec)}s" if args.time_budget_sec > 0 else "") + args.tag
    return f"results/docking_{target}_dock_norm_timed_morgan/{sub}"

def cmd(target, seed):
    return [args.python, "experiments/run_docking_gp_baselines_timed.py",
            "--graph_dir", f"data/graphs/{target}", "--target", target,
            "--objective", "dock_norm", "--num_actions", "-1", "--T", "300",
            "--baseline", args.baseline, "--features", "morgan", "--kernel", "tanimoto",
            "--morgan_radius", "2", "--morgan_bits", "2048",
            "--emb_cache_dir", "results/emb_cache_public",
            "--ucb_beta", "2.0", "--ei_xi", "0.0", "--init_random_steps", "5",
            "--exp_result_folder", os.path.dirname(result_dir(target)) if args.time_budget_sec <= 0
                                   else result_dir(target),
            "--time_budget_sec", str(args.time_budget_sec),
            "--seed", str(seed)]

def already_done(rdir, seed):
    for f in glob.glob(os.path.join(BASE, rdir, "**", "*.json"), recursive=True):
        try:
            if json.load(open(f)).get("params", {}).get("seed") == seed:
                return True
        except Exception:
            pass
    return False

def run_wave(jobs):
    q = queue.Queue()
    for j in jobs:
        q.put(j)

    def worker(gpu):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, OMP_NUM_THREADS="4", PYTHONUNBUFFERED="1")
        while True:
            try:
                name, c = q.get_nowait()
            except queue.Empty:
                return
            t0 = time.time()
            with open(os.path.join(LOG_DIR, f"{name}.log"), "w") as lf:
                r = subprocess.run(c, cwd=BASE, env=env, stdout=lf, stderr=subprocess.STDOUT)
            tag = "OK" if r.returncode == 0 else f"FAIL({r.returncode})"
            print(f"[{tag}] {name} gpu{gpu} {(time.time() - t0) / 60:.1f} min", flush=True)

    threads = [threading.Thread(target=worker, args=(g,)) for g in args.gpus.split(",")]
    for th in threads: th.start()
    for th in threads: th.join()

targets = args.targets.split(",")
seeds = parse_seeds(args.seeds)
todo = [(t, s) for s in seeds for t in targets if not already_done(result_dir(t), s)]
first = {}
for t, s in todo:
    cache = os.path.join(BASE, "results/emb_cache_public", f"morgan_{t}_r2_b2048.npy")
    if not os.path.exists(cache):          # only targets still missing a cache need a lone first run
        first.setdefault(t, (t, s))
wave1 = [(f"{t}_s{s}", cmd(t, s)) for t, s in first.values()]
wave2 = [(f"{t}_s{s}", cmd(t, s)) for t, s in todo if (t, s) not in first.values()]
print(f"Planned {len(todo)} jobs ({len(wave1)} cache-building first)", flush=True)
run_wave(wave1)
run_wave(wave2)
print("ALL DONE.", flush=True)
