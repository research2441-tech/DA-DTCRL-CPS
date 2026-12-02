"""Constrained predictive switching layer (Section 5.1 of the paper).

For every candidate switching sequence over the horizon N_p the layer predicts the converter
current (Eq. 24), the dc-link voltage (discrete Eq. 3) and the objective vector phi (Eq. 6),
removes candidates outside the feasible set (Eq. 25) and returns the minimiser of Eq. 26:

    u* = argmin_{u in U_f}  sum_j  lambda(t)^T phi_hat(t+j | u)
"""
import itertools
import numpy as np
from pq_env import SWITCH_STATES, inst_reactive

OBJECTIVES = ("harmonic", "reactive", "dc_link", "transient", "switching_energy")


class ReferenceGenerator:
    """Outer loop: sinusoidal source-current reference in phase with the positive-sequence voltage.

    P_s* = P_L(avg) - P_PV + P_dc,  P_dc from a PI loop on the dc-link voltage.
    i_s* = P_s* v1 / (1.5 V1pk^2),  i_c* = i_L - i_s*
    """

    def __init__(self, cfg):
        s = cfg["system"]
        self.Ts = s["control_sampling_interval_s"]
        self.Vref = s["dc_link_reference_V"]
        n = int(round(1.0 / s["grid_frequency_Hz"] / self.Ts))
        self.buf = np.zeros(n)
        self.k = 0
        self.integ = 0.0
        self.kp, self.ki = 60.0, 1500.0

    def __call__(self, meas):
        self.buf[self.k % len(self.buf)] = meas["p_L"]
        self.k += 1
        p_l = self.buf[:min(self.k, len(self.buf))].mean()
        err = self.Vref - meas["vdc"]
        self.integ = np.clip(self.integ + self.ki * err * self.Ts, -2e4, 2e4)
        p_dc = self.kp * err + self.integ
        p_s = p_l - meas["p_pv"] + p_dc
        v1 = meas["v1"]
        v1pk2 = max(float(v1 @ v1) / 1.5, 1.0)
        i_s_ref = p_s * v1 / (1.5 * v1pk2)
        return i_s_ref


class PredictiveSwitching:
    def __init__(self, cfg, enforce_constraints=True):
        s = cfg["system"]
        self.Ts = s["control_sampling_interval_s"]
        self.Lf, self.Rf, self.C = s["filter_inductance_H"], s["filter_resistance_ohm"], s["dc_link_capacitance_F"]
        self.Vref = s["dc_link_reference_V"]
        self.Imax = s["converter_current_limit_A"]
        self.vmin, self.vmax = s["dc_link_min_V"], s["dc_link_max_V"]
        self.dSmax = s["max_leg_transitions_per_sample"]
        self.Vsw, self.Isw = s["switching_ref_voltage_V"], s["switching_ref_current_A"]
        self.In = self.Isw * np.sqrt(2.0)
        self.Srated = s["converter_rating_VA"]
        self.loss_frac = s["loss_fraction"]
        self.Np = cfg["predictive"]["horizon_steps"]
        self.enforce = enforce_constraints
        self.seqs = np.array(list(itertools.product(range(8), repeat=self.Np)))  # (8^Np, Np)
        self.rho = 0.5  # required geometric decay of the tracking error (transient-recovery term)

    def objective_terms(self, i_s_pred, i_s_ref, v_g, vdc, S, S_prev, i_c, e_prev, e_now):
        """phi = [e_h^2, e_q^2, e_v^2, e_r^2, E_sw] for arrays of candidates (Eq. 6 and Eq. 9)."""
        e_h = np.linalg.norm(i_s_pred - i_s_ref, axis=-1) / self.In
        e_q = inst_reactive(v_g, i_s_pred) / self.Srated
        e_v = (vdc - self.Vref) / (self.vmax - self.Vref)
        e_r = np.maximum(0.0, e_h - self.rho * e_prev)
        E_sw = np.abs(S - S_prev).sum(-1) / 3.0 * (vdc / self.Vsw) * (np.abs(i_c) / self.Isw).mean(-1)
        return np.stack([e_h ** 2, e_q ** 2, e_v ** 2, e_r ** 2, E_sw], -1), e_h

    def decide(self, lam, meas, prev_meas, i_s_ref, i_s_ref_prev):
        """Return the first switching state of the best feasible sequence, its phi and a violation flag."""
        lam = np.asarray(lam, dtype=float)
        n = len(self.seqs)
        a = 1.0 - self.Rf * self.Ts / self.Lf
        b = self.Ts / self.Lf
        i_c = np.repeat(meas["i_c"][None], n, 0)
        vdc = np.full(n, meas["vdc"])
        S_prev = np.repeat(meas["S"][None], n, 0)
        e_prev = np.full(n, np.linalg.norm(meas["i_s"] - i_s_ref) / self.In)
        cost = np.zeros(n)
        feasible = np.ones(n, dtype=bool)
        phi_first = None
        for j in range(1, self.Np + 1):
            # linear extrapolation of exogenous signals over the short horizon
            v_g = meas["v_g"] + j * (meas["v_g"] - prev_meas["v_g"])
            i_L = meas["i_L"] + j * (meas["i_L"] - prev_meas["i_L"])
            i_ref = i_s_ref + j * (i_s_ref - i_s_ref_prev)
            S = SWITCH_STATES[self.seqs[:, j - 1]]
            v_c = vdc[:, None] * (S - S.mean(1, keepdims=True))
            i_c = a * i_c + b * (v_c - (v_g - v_g.mean()))
            p_c = (v_g[None] * i_c).sum(1)
            vdc = np.sqrt(np.maximum(vdc ** 2 + 2 * self.Ts / self.C * (meas["p_pv"] - p_c - self.loss_frac * np.abs(p_c)), 1.0))
            i_s = i_L[None] - i_c
            phi, e_h = self.objective_terms(i_s, i_ref[None], v_g[None], vdc, S, S_prev, i_c, e_prev, None)
            cost += phi @ lam
            feasible &= (np.abs(i_c).max(1) <= self.Imax) & (vdc >= self.vmin) & (vdc <= self.vmax) \
                & (np.abs(S - S_prev).sum(1) <= self.dSmax)
            if j == 1:
                phi_first = phi
            S_prev, e_prev = S, e_h
        violated = False
        if self.enforce:
            if feasible.any():
                cost = np.where(feasible, cost, np.inf)
            else:
                violated = True  # no admissible candidate: keep the least-cost one and report it
        best = int(np.argmin(cost))
        return SWITCH_STATES[self.seqs[best, 0]], phi_first[best], violated or not feasible[best]
