"""Operating-condition difficulty estimator (Eqs. 4-5 of the paper).

Six raw indicators z_k are computed from rolling one-cycle histories, normalised with bounds
taken from the admissible operating range (never from test data) and combined as
    D_t = sum_k w_k * clip((z_k - z_nom) / (z_lim - z_nom), 0, 1).
"""
import numpy as np
from collections import deque


class DifficultyEstimator:
    def __init__(self, cfg):
        d, s = cfg["difficulty"], cfg["system"]
        self.w = np.asarray(d["weights"], dtype=float)
        assert abs(self.w.sum() - 1.0) < 1e-9
        self.z_nom = np.asarray(d["nominal"], dtype=float)
        self.z_lim = np.asarray(d["limit"], dtype=float)
        self.Ts = s["control_sampling_interval_s"]
        self.n = int(round(1.0 / s["grid_frequency_Hz"] / self.Ts))
        self.In = s["switching_ref_current_A"] * np.sqrt(2.0)
        self.Prated = s["pv_rated_power_W"]
        self.Srated = s["converter_rating_VA"]
        self.Vref = s["dc_link_reference_V"]
        self.err = deque(maxlen=self.n)
        self.iL2 = deque(maxlen=self.n)
        self.sw = deque(maxlen=self.n)
        self.ppv = deque(maxlen=2 * self.n)
        self.pL = deque(maxlen=2 * self.n)
        self.z = np.zeros(6)
        self.zbar = np.zeros(6)

    def update(self, meas, i_s_ref):
        self.err.append(np.linalg.norm(meas["i_s"] - i_s_ref) / self.In)
        self.iL2.append(meas["i_L"] ** 2)
        self.sw.append(meas["S"])
        self.ppv.append(meas["p_pv"])
        self.pL.append(meas["p_L"])
        z = np.zeros(6)
        z[0] = np.sqrt(np.mean(np.square(self.err)))                       # current distortion
        z[1] = abs(meas["vdc"] - self.Vref) / self.Vref                     # dc-link deviation
        if len(self.ppv) == self.ppv.maxlen:
            p = np.asarray(self.ppv)
            z[2] = abs(p[self.n:].mean() - p[:self.n].mean()) / self.Prated  # PV variation per cycle
            q = np.asarray(self.pL)
            z[3] = abs(q[self.n:].mean() - q[:self.n].mean()) / self.Srated  # load variation per cycle
        rms = np.sqrt(np.mean(self.iL2, axis=0))
        z[4] = (rms.max() - rms.min()) / max(rms.mean(), 1e-6)              # phase imbalance
        if len(self.sw) > 1:
            z[5] = np.abs(np.diff(np.asarray(self.sw), axis=0)).mean()     # switching activity
        self.z = z
        self.zbar = np.clip((z - self.z_nom) / (self.z_lim - self.z_nom), 0.0, 1.0)  # Eq. 4
        return float(self.w @ self.zbar)                                    # Eq. 5
