"""Evaluate trained DA-DTCRL-CPS policies, ablations and baselines on the four scenario classes.

Every controller sees exactly the same scenario realisations (same seeds).
Outputs
    python_eval_runs.csv      one row per controller x scenario x repetition
    python_eval_summary.csv   mean and standard deviation per controller and scenario class

Usage
    python evaluate.py                       # 30 repetitions, policies from train.py
    python evaluate.py --reps 2 --untrained  # pipeline check without trained policies
"""
import argparse
import warnings
import csv
import json
import os
import numpy as np
import scenarios
from controllers import FixedWeightMPC, PIController
from simulate import run_episode
from train import build, VARIANTS


def controllers(cfg, untrained):
    out = [PIController(cfg), FixedWeightMPC(cfg)]
    for v in VARIANTS:
        path = f"policy_{v}.npz"
        if not os.path.exists(path) and not untrained:
            print(f"skip {v}: {path} not found (run: python train.py --variant {v})")
            continue
        agent, ctrl = build(cfg, v, 0)
        if os.path.exists(path):
            agent.load(path)
        ctrl.name = "da_dtcrl_cps" if v == "full" else f"ablation_{v}"
        out.append(ctrl)
    return out


def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--reps", type=int, default=None)
    ap.add_argument("--duration", type=float, default=0.4)
    ap.add_argument("--untrained", action="store_true")
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    reps = a.reps or cfg["evaluation"]["repetitions"]
    base = cfg["evaluation"]["seed"]
    rows = []
    ctrls = controllers(cfg, a.untrained)
    for kind in scenarios.EVAL_KINDS:
        for r in range(reps):
            sc = scenarios.sample(kind, base + 1000 * scenarios.EVAL_KINDS.index(kind) + r, a.duration)
            for c in ctrls:
                m, _ = run_episode(c, sc, cfg)
                rows.append({"controller": c.name, "scenario": kind, "rep": r, **{k: float(v) for k, v in m.items()}})
                print(kind, r, c.name, {k: round(float(v), 3) for k, v in m.items() if k in ("thd_percent", "power_factor", "switching_events")}, flush=True)
    keys = list(rows[0].keys())
    with open("python_eval_runs.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, keys); wr.writeheader(); wr.writerows(rows)
    metrics = keys[3:]
    with open("python_eval_summary.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["controller", "scenario", "n"] + [f"{m}_{s}" for m in metrics for s in ("mean", "std")])
        for c in dict.fromkeys(r["controller"] for r in rows):
            for kind in scenarios.EVAL_KINDS:
                sel = [r for r in rows if r["controller"] == c and r["scenario"] == kind]
                vals = []
                for m in metrics:
                    x = np.array([r[m] for r in sel], float)
                    vals += [np.nanmean(x), np.nanstd(x)]
                wr.writerow([c, kind, len(sel)] + [f"{v:.4f}" for v in vals])
    print("wrote python_eval_runs.csv and python_eval_summary.csv")


if __name__ == "__main__":
    main()
