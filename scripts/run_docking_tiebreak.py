#!/usr/bin/env python
"""Within-cluster pick control for ScaleGNN-PE (reviewer W1).

Under Eq. 14 every arm in a pivchol cluster gets the representative's mean/variance, so
the (C.1) argmax is a tie across the winning cluster. This sweep compares three ways of
picking the queried molecule, all on the Figure 1 fullntk config (pivchol both, M=1000,
neuron 1024):
  first          : lowest-indexed unpulled member of the bandit-chosen cluster (paper default)
  random         : uniform unpulled member of the bandit-chosen cluster
  random_cluster : uniform cluster + uniform member -- ignores the bandit (control)

--pefts runs the same control on the PEFT variants (last_layer, lora: rank 8, alpha 16, as in
Figure 1). --first_seeds restricts the `first` policy to a few seeds, enough to check that it
reproduces the published runs, which then stand in for the remaining seeds.

Outputs: results/docking_<TARGET>_dock_norm_tiebreak[_<peft>]/<policy>/*.json. Resumable.

    python scripts/run_docking_tiebreak.py --targets 3CLPro,rtcb,6T2W --seeds 0-9
    python scripts/run_docking_tiebreak.py --pefts last_layer,lora --first_seeds 0
"""
import argparse, os, sys, glob, json, subprocess, threading, queue, time

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
POLICIES = ("first", "random", "random_cluster")

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--targets", type=str, default="3CLPro,rtcb,6T2W")
ap.add_argument("--policies", type=str, default=",".join(POLICIES))
ap.add_argument("--seeds", type=str, default="0-9")
ap.add_argument("--pefts", type=str, default="none", help="comma list of none,last_layer,lora")
ap.add_argument("--first_seeds", type=str, default=None,
                help="seeds for the `first` policy (default: same as --seeds)")
ap.add_argument("--gpus", type=str, default="0,1,2,3,4,5,6,7")
ap.add_argument("--python", type=str, default="/home/chong/miniconda3/envs/gnnpe/bin/python")
args = ap.parse_args()

def parse_seeds(spec):
    out = []
    for part in filter(None, (p.strip() for p in spec.split(","))):
        a, _, b = part.partition("-")
        out.extend(range(int(a), int(b or a) + 1))
    return out

LOG_DIR = os.path.join(BASE, "results", ".tiebreak_logs")
os.makedirs(LOG_DIR, exist_ok=True)

PEFT_ARGS = {"none": [], "last_layer": ["--peft", "last_layer"],
             "lora": ["--peft", "lora", "--lora_rank", "8", "--lora_alpha", "16"]}

def result_dir(target, policy, peft="none"):
    suffix = "" if peft == "none" else f"_{peft}"
    return f"results/docking_{target}_dock_norm_tiebreak{suffix}/{policy}"

def cmd(target, policy, seed, peft="none"):
    return [args.python, "experiments/run_docking_peft_timed.py",
            "--graph_dir", f"data/graphs/{target}", "--target", target,
            "--objective", "dock_norm", "--num_actions", "-1", "--T", "300",
            "--neuron_per_layer", "1024", "--num_mlp_layers_alg", "2",
            "--train_modes", "finetune",
            "--domain_scan_method", "pivchol", "--domain_scan_apply_to", "both",
            "--scan_pivchol_m", "1000", "--scan_matfree", "true",
            "--scan_cache_dir", "results/scan_cache_public",
            "--scan_tie_break", policy, *PEFT_ARGS[peft],
            "--exp_result_folder", result_dir(target, policy, peft), "--seed", str(seed)]

def already_done(rdir, seed):
    for f in glob.glob(os.path.join(BASE, rdir, "**", "*.json"), recursive=True):
        try:
            if json.load(open(f)).get("params", {}).get("seed") == seed:
                return True
        except Exception:
            pass
    return False

jobs = queue.Queue()
n = 0
first_seeds = set(parse_seeds(args.first_seeds)) if args.first_seeds else None
for s in parse_seeds(args.seeds):            # seed-major so partial sweeps stay balanced
    for f in args.pefts.split(","):
        for t in args.targets.split(","):
            for p in args.policies.split(","):
                if p == "first" and first_seeds is not None and s not in first_seeds:
                    continue
                if not already_done(result_dir(t, p, f), s):
                    tag = "" if f == "none" else f"{f}_"
                    jobs.put((f"{tag}{t}_{p}_s{s}", cmd(t, p, s, f)))
                    n += 1
print(f"Planned {n} jobs", flush=True)

def worker(gpu):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, OMP_NUM_THREADS="4")
    while True:
        try:
            name, c = jobs.get_nowait()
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
print("ALL DONE.", flush=True)
