"""Operating-scenario generator for the four evaluation classes used in the paper.

Class 1  normal      : steady PV, nonlinear loading, no grid event
Class 2  transition  : independent PV ramps and load steps
Class 3  composite   : nonlinear loading + phase imbalance + grid-voltage disturbance (+ PV ramp)
Class 4  unseen      : PV/load combinations drawn from ranges excluded from training

Every scenario is a deterministic function of time once it has been sampled from a seed,
so all controllers can be run on exactly the same profile.
"""
import json
import numpy as np

HARMONIC_ORDERS = np.array([5, 7, 11, 13])
# share of each harmonic in the nonlinear-load current (fraction of fundamental)
BASE_HARMONIC_SHARE = np.array([0.35, 0.20, 0.12, 0.08])


def _ramp(t, t0, t1, a, b):
    if t <= t0:
        return a
    if t >= t1:
        return b
    return a + (b - a) * (t - t0) / (t1 - t0)


class Scenario:
    """Time-varying description of irradiance, load and grid voltage."""

    def __init__(self, kind, rng, duration=0.4):
        self.kind = kind
        self.duration = duration
        r = rng
        unseen = kind == "unseen"
        # irradiance profile (per unit of rated PV power)
        self.g0 = r.uniform(0.40, 0.60) if not unseen else r.uniform(0.22, 0.32)
        self.g1 = self.g0
        self.t_pv0 = self.t_pv1 = duration
        if kind in ("transition", "composite", "unseen"):
            self.g1 = r.uniform(0.10, 0.25) if not unseen else r.uniform(0.62, 0.72)
            self.t_pv0 = r.uniform(0.10, 0.15)
            ramp = r.uniform(0.01, 0.05) if not unseen else r.uniform(0.002, 0.008)
            self.t_pv1 = self.t_pv0 + ramp
        # load: fundamental amplitude (A peak), displacement angle, nonlinear share
        self.i_lin = r.uniform(30, 38) if not unseen else r.uniform(38, 42)
        self.phi_lin = r.uniform(0.30, 0.50) if not unseen else r.uniform(0.55, 0.70)
        self.nl_on_t = 0.0 if kind == "normal" else r.uniform(0.18, 0.22)
        self.nl_amp0 = r.uniform(5, 9) if kind != "normal" else r.uniform(12, 16)
        self.nl_amp1 = r.uniform(14, 18) if not unseen else r.uniform(17, 20)
        if kind == "normal":
            self.nl_amp1 = self.nl_amp0  # nonlinear load present and constant from t = 0
        share = BASE_HARMONIC_SHARE * (r.uniform(0.85, 1.15, 4) if not unseen else r.uniform(1.05, 1.2, 4))
        self.h_share = share
        # phase imbalance (per-phase scaling of the load)
        self.unb = np.ones(3)
        self.t_unb = duration
        if kind in ("composite", "unseen"):
            lvl = r.uniform(0.10, 0.20) if not unseen else r.uniform(0.22, 0.30)
            self.unb = np.array([1.0, 1.0 - lvl, 1.0 + lvl])
            self.t_unb = r.uniform(0.22, 0.26)
        # grid voltage disturbance
        self.sag_depth = 0.0
        self.t_sag0 = self.t_sag1 = duration
        if kind in ("composite", "unseen"):
            self.sag_depth = r.uniform(0.10, 0.20) if not unseen else r.uniform(0.20, 0.28)
            self.t_sag0 = r.uniform(0.26, 0.30)
            self.t_sag1 = self.t_sag0 + r.uniform(0.04, 0.07)
        self.v_bg5 = 0.01  # background 5th-harmonic voltage distortion
        # disturbance instants, used for recovery-time measurement
        self.events = sorted(set(t for t in (self.t_pv0, self.nl_on_t, self.t_unb, self.t_sag0, self.t_sag1)
                                 if 0.05 < t < duration))

    # ------------------------------------------------------------------
    def irradiance(self, t):
        return _ramp(t, self.t_pv0, self.t_pv1, self.g0, self.g1)

    def voltage_scale(self, t):
        m = np.ones(3)
        if self.t_sag0 <= t < self.t_sag1:
            m[:] = 1.0 - self.sag_depth
            m[0] -= 0.5 * self.sag_depth  # deeper on phase a: unbalanced sag
        return m

    def nonlinear_amp(self, t):
        return self.nl_amp1 if t >= self.nl_on_t else self.nl_amp0

    def imbalance(self, t):
        return self.unb if t >= self.t_unb else np.ones(3)

    def to_dict(self):
        out = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in self.__dict__.items()}
        return out


def sample(kind, seed, duration=0.4):
    return Scenario(kind, np.random.default_rng(seed), duration)


TRAIN_KINDS = ("normal", "transition", "composite")
EVAL_KINDS = ("normal", "transition", "composite", "unseen")


if __name__ == "__main__":
    for k in EVAL_KINDS:
        print(k, json.dumps(sample(k, 1).to_dict())[:300], "...")
