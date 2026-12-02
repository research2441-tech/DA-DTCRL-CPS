"""Offline training of the DA-DTCRL-CPS policy (Section 4.3).

Exploration happens only here. Episodes mix normal, transitional and composite scenarios;
the 'unseen' class is never used for training.

Reward (Eqs. 20-21):  r_t = -w(D_t)^T phi(t) - r_c(t),  w(D) = (1 - D) w_lo + D w_hi

Usage
    python train.py                          # full run with config.json settings (1,500 episodes)
    python train.py --episodes 5 --quick     # smoke test
    python train.py --variant no_difficulty  # ablations: no_difficulty | no_distributional | single_critic | no_constraints
"""
import argparse
import json
import time
import numpy as np
import scenarios
from controllers import DTCRLController
from dtcrl_agent import DTCRLAgent
from pq_env import PQEnv

VARIANTS = {
    "full": dict(),
    "no_difficulty": dict(use_difficulty=False),
    "no_distributional": dict(n_quantiles=1),
    "single_critic": dict(twin=False),
    "no_constraints": dict(enforce_constraints=False),
}


def build(cfg, variant, seed):
    v = VARIANTS[variant]
    agent = DTCRLAgent(cfg, seed=seed, n_quantiles=v.get("n_quantiles"), twin=v.get("twin", True))
    ctrl = DTCRLController(cfg, agent, use_difficulty=v.get("use_difficulty", True),
                           enforce_constraints=v.get("enforce_constraints", True))
    return agent, ctrl


def train(cfg, variant="full", episodes=None, seed=0, out=None, log_every=10):
    lc, rc = cfg["learning"], cfg["reward"]
    episodes = episodes or lc["training_episodes"]
    rng = np.random.default_rng(seed)
    agent, ctrl = build(cfg, variant, seed)
    ctrl.explore = True
    w_lo, w_hi = np.asarray(rc["w_low_difficulty"]), np.asarray(rc["w_high_difficulty"])
    scale = np.asarray(cfg["predictive"]["objective_scale"])
    log = []
    t0 = time.time()
    for ep in range(episodes):
        kind = scenarios.TRAIN_KINDS[rng.integers(len(scenarios.TRAIN_KINDS))]
        sc = scenarios.sample(kind, int(rng.integers(1 << 30)), lc["episode_length_s"])
        env = PQEnv(cfg, sc)
        pend = {"s": None, "a": None, "r": [], "loss": []}

        def hook(X, D, e, lam):
            s_now = (X, D, e)
            if pend["s"] is not None and pend["r"]:
                agent.buffer.add(pend["s"], pend["a"], rc["reward_scale"] * float(np.mean(pend["r"])), s_now)
                l = agent.update()
                if l is not None:
                    pend["loss"].append(l)
            pend["s"], pend["a"], pend["r"] = s_now, lam, []

        ctrl.hook = hook
        ctrl.reset()
        meas = env.reset(); prev = meas
        for _ in range(int(round(sc.duration / env.Ts))):
            S, info = ctrl.step(meas, prev)
            prev, meas = meas, env.step(S)
            D = info["D"]
            w = (1 - D) * w_lo + D * w_hi
            pend["r"].append(-float(w @ (info["phi"] * scale)) - rc["constraint_penalty"] * float(info["violation"]))
        ep_ret = rc["reward_scale"] * float(np.mean(pend["r"])) if pend["r"] else 0.0
        log.append({"episode": ep, "kind": kind, "mean_reward": ep_ret,
                    "critic_loss": float(np.mean(pend["loss"])) if pend["loss"] else np.nan})
        if (ep + 1) % log_every == 0 or ep == episodes - 1:
            last = log[-log_every:]
            print(f"[{variant}] ep {ep + 1}/{episodes}  reward {np.mean([x['mean_reward'] for x in last]):.4f}  "
                  f"loss {np.nanmean([x['critic_loss'] for x in last]):.4f}  {time.time() - t0:.0f}s", flush=True)
    out = out or f"policy_{variant}.npz"
    agent.save(out)
    with open(out.replace(".npz", "_log.json"), "w") as f:
        json.dump(log, f)
    return agent


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--variant", default="full", choices=list(VARIANTS))
    ap.add_argument("--episodes", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quick", action="store_true", help="short episodes and small batches for a smoke test")
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    if a.quick:
        cfg["learning"]["episode_length_s"] = 0.1
        cfg["learning"]["batch_size"] = 32
        cfg["learning"]["priority_update_interval_steps"] = 20
    train(cfg, a.variant, a.episodes, a.seed, log_every=1 if a.quick else 10)
