"""Closed-loop simulation of one scenario and computation of the paper's metrics."""
import numpy as np
from pq_env import PQEnv
from metrics import thd, power_factor, compensation_accuracy, dc_ripple, recovery_time, switching_summary


def run_episode(controller, scenario, cfg, record=False):
    env = PQEnv(cfg, scenario)
    controller.reset()
    meas = env.reset()
    prev = meas
    T = int(round(scenario.duration / env.Ts))
    H = {k: [] for k in ("t", "i_s", "v_g", "vdc", "q_g", "q_L", "S", "esw", "err", "D", "lam", "viol")}
    In = cfg["system"]["switching_ref_current_A"] * np.sqrt(2)
    for _ in range(T):
        S, info = controller.step(meas, prev)
        prev = meas
        meas = env.step(S)
        phi = info["phi"]
        esw = phi[4] if phi is not None else abs(meas["S"] - prev["S"]).sum() / 3 * meas["vdc"] / cfg["system"]["switching_ref_voltage_V"] * np.abs(meas["i_c"]).mean() / cfg["system"]["switching_ref_current_A"]
        H["t"].append(meas["t"]); H["i_s"].append(meas["i_s"]); H["v_g"].append(meas["v_g"])
        H["vdc"].append(meas["vdc"]); H["q_g"].append(meas["q_g"]); H["q_L"].append(meas["q_L"])
        H["S"].append(meas["S"]); H["esw"].append(esw); H["D"].append(info["D"])
        H["err"].append(max(np.abs(meas["i_s"] - info["i_ref"]).max() / In,
                            abs(meas["vdc"] - cfg["system"]["dc_link_reference_V"]) / cfg["system"]["dc_link_reference_V"]))
        H["lam"].append(info["lambda"] if info["lambda"] is not None else np.full(5, np.nan))
        H["viol"].append(info["violation"])
    H = {k: np.asarray(v) for k, v in H.items()}
    return summarize(H, scenario, cfg, controller), (H if record else None)


def summarize(H, scenario, cfg, controller):
    Ts = cfg["system"]["control_sampling_interval_s"]
    mc = cfg["metrics"]
    i_s, v_g = H["i_s"], H["v_g"]
    n = int(round(1.0 / cfg["system"]["grid_frequency_Hz"] / Ts))
    smooth = lambda x, m: np.convolve(x, np.ones(m) / m, mode="same")
    q_g, q_L = smooth(H["q_g"], n), smooth(H["q_L"], n)   # cycle-averaged reactive power
    err = smooth(H["err"], 20)                             # 2 ms average of the tracking error
    events, esw = switching_summary(H["S"], H["esw"])
    # worst-case recovery over all disturbance instants of the scenario (Eq. 13)
    # tolerance band: pre-disturbance error level (one cycle) widened by recovery_tolerance (relative)
    recs = []
    for t_d in scenario.events:
        k0 = int(round(t_d / Ts))
        base = float(np.mean(err[max(0, k0 - n):k0])) if k0 > n else float(np.mean(err[:n]))
        recs.append(recovery_time(err, Ts, t_d, base * (1.0 + mc["recovery_tolerance"]), mc["recovery_hold_s"]))
    rec = np.nanmax(recs) if recs and not np.all(np.isnan(recs)) else np.nan
    return {
        "thd_percent": float(np.mean([thd(i_s[:, p], Ts) for p in range(3)])),
        "power_factor": float(np.mean([power_factor(v_g[:, p], i_s[:, p], Ts) for p in range(3)])),
        "compensation_accuracy_percent": compensation_accuracy(q_g[n:], q_L[n:]),
        "dc_ripple_percent": dc_ripple(H["vdc"][len(H["vdc"]) // 4:], cfg["system"]["dc_link_reference_V"]),
        "switching_events": events,
        "switching_energy_norm": esw,
        "recovery_time_ms": rec * 1e3 if rec == rec else np.nan,
        "mean_latency_us": 1e6 * float(np.mean(controller.latency)),
        "constraint_violations": int(np.sum(H["viol"])),
        "mean_difficulty": float(np.mean(H["D"])),
    }
