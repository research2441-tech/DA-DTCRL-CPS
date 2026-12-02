"""Controllers: DA-DTCRL-CPS (and its ablations), fixed-weight FCS-MPC and PI baselines."""
import time
import numpy as np
from collections import deque
from pq_env import SWITCH_STATES
from predictive_switching import PredictiveSwitching, ReferenceGenerator
from difficulty import DifficultyEstimator


def obs_vector(meas, i_s_ref, cfg, z0):
    """14-channel normalised measurement vector x_t used by the temporal encoder."""
    s = cfg["system"]
    Vpk = s["grid_voltage_ll_rms_V"] * np.sqrt(2 / 3)
    In = s["switching_ref_current_A"] * np.sqrt(2)
    return np.concatenate([
        meas["v_g"] / Vpk, meas["i_s"] / In, meas["i_L"] / In,
        [meas["p_pv"] / s["pv_rated_power_W"], (meas["vdc"] - s["dc_link_reference_V"]) / 70.0,
         meas["q_g"] / s["converter_rating_VA"], z0, meas["S"].mean()]]).astype(np.float64)


class BaseController:
    name = "base"

    def __init__(self, cfg):
        self.cfg = cfg
        self.Ts = cfg["system"]["control_sampling_interval_s"]

    def reset(self):
        self.ref = ReferenceGenerator(self.cfg)
        self.diff = DifficultyEstimator(self.cfg)
        self.i_ref_prev = np.zeros(3)
        self.D = 0.0
        self.latency = []

    def references(self, meas):
        i_ref = self.ref(meas)
        self.D = self.diff.update(meas, i_ref)
        return i_ref


class FixedWeightMPC(BaseController):
    """Conventional FCS-MPC: same predictive layer, constant objective weights."""
    name = "fcs_mpc"

    def __init__(self, cfg, weights=None):
        super().__init__(cfg)
        self.lam = np.asarray(weights if weights is not None else [0.2] * 5)
        self.layer = PredictiveSwitching(cfg)

    def step(self, meas, prev):
        t0 = time.perf_counter()
        i_ref = self.references(meas)
        S, phi, viol = self.layer.decide(self.scaled(self.lam), meas, prev, i_ref, self.i_ref_prev)
        self.i_ref_prev = i_ref
        self.latency.append(time.perf_counter() - t0)
        return S, {"phi": phi, "violation": viol, "lambda": self.lam, "D": self.D, "i_ref": i_ref}

    def scaled(self, lam):
        return np.asarray(lam) * np.asarray(self.cfg["predictive"]["objective_scale"])


class PIController(BaseController):
    """Stationary-frame PI current loop with nearest-voltage-vector selection."""
    name = "pi"

    def reset(self):
        super().reset()
        self.integ = np.zeros(3)

    def step(self, meas, prev):
        t0 = time.perf_counter()
        s = self.cfg["system"]
        i_ref = self.references(meas)
        i_c_ref = meas["i_L"] - i_ref
        err = i_c_ref - meas["i_c"]
        kp = 0.6 * s["filter_inductance_H"] / self.Ts
        self.integ = np.clip(self.integ + 400.0 * err * self.Ts * kp, -200, 200)
        v_ref = meas["v_g"] - meas["v_g"].mean() + kp * err + self.integ
        v_c = meas["vdc"] * (SWITCH_STATES - SWITCH_STATES.mean(1, keepdims=True))
        S = SWITCH_STATES[int(np.argmin(np.linalg.norm(v_c - v_ref, axis=1)))]
        self.i_ref_prev = i_ref
        self.latency.append(time.perf_counter() - t0)
        return S, {"phi": None, "violation": False, "lambda": None, "D": self.D, "i_ref": i_ref}


class DTCRLController(BaseController):
    """DA-DTCRL-CPS: TCN encoder + difficulty index + distributional twin-critic policy + CPS layer."""
    name = "da_dtcrl_cps"

    def __init__(self, cfg, agent, use_difficulty=True, enforce_constraints=True, explore=False):
        super().__init__(cfg)
        self.agent = agent
        self.use_difficulty = use_difficulty
        self.layer = PredictiveSwitching(cfg, enforce_constraints)
        self.L = cfg["learning"]["tcn_window_samples"]
        self.every = cfg["learning"]["priority_update_interval_steps"]
        self.explore = explore
        self.hook = None  # called as hook(X, D, e, lam) at every priority update (used for training)

    def reset(self):
        super().reset()
        self.window = deque(maxlen=self.L)
        self.k = 0
        self.lam = np.full(5, 0.2)
        self.e_acc = np.zeros(5)
        self.n_acc = 0

    def policy_state(self):
        X = np.asarray(self.window)
        if len(X) < self.L:
            X = np.vstack([np.repeat(X[:1], self.L - len(X), 0), X])
        D = self.D if self.use_difficulty else 0.0
        e = self.e_acc / max(self.n_acc, 1)
        return X, D, e

    def step(self, meas, prev):
        t0 = time.perf_counter()
        i_ref = self.references(meas)
        self.window.append(obs_vector(meas, i_ref, self.cfg, self.diff.z[0]))
        if self.k % self.every == 0:
            X, D, e = self.policy_state()
            self.lam = self.agent.act(X, D, e, explore=self.explore)
            if self.hook is not None:
                self.hook(X, D, e, self.lam)
            self.e_acc[:] = 0.0
            self.n_acc = 0
        S, phi, viol = self.layer.decide(np.asarray(self.lam) * np.asarray(self.cfg["predictive"]["objective_scale"]),
                                         meas, prev, i_ref, self.i_ref_prev)
        self.e_acc += np.sqrt(np.maximum(phi, 0.0)) if phi is not None else 0
        self.n_acc += 1
        self.i_ref_prev = i_ref
        self.k += 1
        self.latency.append(time.perf_counter() - t0)
        return S, {"phi": phi, "violation": viol, "lambda": self.lam, "D": self.D, "i_ref": i_ref}
