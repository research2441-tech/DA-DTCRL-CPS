"""Discrete-time model of the renewable-integrated low-voltage system (Fig. 1 of the paper).

Plant: PV array -> dc link (C_dc) -> two-level three-leg VSC -> L_f/R_f filter -> PCC,
with linear and nonlinear loads at the PCC. Source current i_s = i_L - i_c.

Converter current (Eq. 24 of the paper, forward Euler):
    i_c(k+1) = (1 - R_f Ts / L_f) i_c(k) + Ts / L_f [v_c(k) - v_pcc(k)]
DC-link energy balance (Eq. 3):
    (C_dc / 2) d(V_dc^2)/dt = P_PV - P_c - P_loss
"""
import numpy as np

THETA = np.array([0.0, -2 * np.pi / 3, 2 * np.pi / 3])
SWITCH_STATES = np.array([[a, b, c] for a in (0, 1) for b in (0, 1) for c in (0, 1)], dtype=float)


def inst_reactive(v, i):
    """Instantaneous reactive power (three-wire definition)."""
    return ((v[..., 1] - v[..., 2]) * i[..., 0] + (v[..., 2] - v[..., 0]) * i[..., 1]
            + (v[..., 0] - v[..., 1]) * i[..., 2]) / np.sqrt(3.0)


class PQEnv:
    def __init__(self, cfg, scenario):
        s = cfg["system"]
        self.cfg = cfg
        self.sc = scenario
        self.Ts = s["control_sampling_interval_s"]
        self.w = 2 * np.pi * s["grid_frequency_Hz"]
        self.Vpk = s["grid_voltage_ll_rms_V"] * np.sqrt(2.0 / 3.0)
        self.Lf, self.Rf, self.C = s["filter_inductance_H"], s["filter_resistance_ohm"], s["dc_link_capacitance_F"]
        self.Vref = s["dc_link_reference_V"]
        self.Ppv_rated = s["pv_rated_power_W"]
        self.loss_frac = s["loss_fraction"]
        self.reset()

    def reset(self):
        self.k = 0
        self.t = 0.0
        self.i_c = np.zeros(3)
        self.vdc = self.Vref
        self.S = np.zeros(3)
        return self.measure()

    # ---------------- exogenous signals ----------------
    def grid_voltage(self, t):
        m = self.sc.voltage_scale(t)
        ph = self.w * t + THETA
        return self.Vpk * (m * np.sin(ph) + self.sc.v_bg5 * np.sin(5 * ph))

    def grid_v1(self, t):
        """Fundamental positive-sequence grid voltage (used for the source-current reference)."""
        m = self.sc.voltage_scale(t).mean()
        return self.Vpk * m * np.sin(self.w * t + THETA)

    def load_current(self, t):
        sc = self.sc
        ph = self.w * t + THETA
        lin = sc.i_lin * np.sin(ph - sc.phi_lin)
        nl = sc.nonlinear_amp(t) * (np.sin(ph) + sum(a * np.sin(h * ph) for h, a in zip((5, 7, 11, 13), sc.h_share)))
        i = sc.imbalance(t) * (lin + nl)
        return i - i.mean()  # three-wire system: no zero sequence

    def pv_power(self, t):
        return self.Ppv_rated * self.sc.irradiance(t)

    # ---------------- plant step ----------------
    def step(self, S):
        S = np.asarray(S, dtype=float)
        v_g = self.grid_voltage(self.t)
        v_c = self.vdc * (S - S.mean())
        v_pcc = v_g - v_g.mean()
        a = 1.0 - self.Rf * self.Ts / self.Lf
        self.i_c = a * self.i_c + self.Ts / self.Lf * (v_c - v_pcc)
        p_c = float(v_g @ self.i_c)
        p_loss = self.loss_frac * abs(p_c)
        e2 = self.vdc ** 2 + 2 * self.Ts / self.C * (self.pv_power(self.t) - p_c - p_loss)
        self.vdc = float(np.sqrt(max(e2, 1.0)))
        self.S_prev, self.S = self.S, S
        self.k += 1
        self.t = self.k * self.Ts
        return self.measure()

    def measure(self):
        t = self.t
        v_g = self.grid_voltage(t)
        i_L = self.load_current(t)
        i_s = i_L - self.i_c
        return {
            "t": t, "v_g": v_g, "v1": self.grid_v1(t), "i_L": i_L, "i_c": self.i_c.copy(), "i_s": i_s,
            "vdc": self.vdc, "p_pv": self.pv_power(t), "q_g": inst_reactive(v_g, i_s),
            "q_L": inst_reactive(v_g, i_L), "p_L": float(v_g @ i_L), "S": self.S.copy(),
        }
