"""Performance metrics (Eqs. 2 and 10-13 of the paper)."""
import numpy as np


def thd(i, Ts, f0=50.0, max_order=40, cycles=5):
    """Source-current THD (%) from an FFT over the last `cycles` fundamental periods (Eq. 2)."""
    n = int(round(cycles / f0 / Ts))
    x = np.asarray(i)[-n:]
    X = np.abs(np.fft.rfft(x)) / n * 2
    k1 = cycles
    I1 = X[k1]
    harm = [X[h * k1] for h in range(2, max_order + 1) if h * k1 < len(X)]
    return 100.0 * np.sqrt(np.sum(np.square(harm))) / max(I1, 1e-9)


def spectrum(i, Ts, f0=50.0, max_order=13, cycles=5):
    n = int(round(cycles / f0 / Ts))
    x = np.asarray(i)[-n:]
    X = np.abs(np.fft.rfft(x)) / n * 2
    I1 = X[cycles]
    return {h: 100.0 * X[h * cycles] / max(I1, 1e-9) for h in range(1, max_order + 1)}


def displacement_pf(v, i, Ts, f0=50.0, cycles=5):
    n = int(round(cycles / f0 / Ts))
    V = np.fft.rfft(np.asarray(v)[-n:])[cycles]
    I = np.fft.rfft(np.asarray(i)[-n:])[cycles]
    return float(np.cos(np.angle(V) - np.angle(I)))


def power_factor(v, i, Ts, f0=50.0):
    """True power factor = cos(phi_1) / sqrt(1 + THD^2) (Eq. 10)."""
    return displacement_pf(v, i, Ts, f0) / np.sqrt(1.0 + (thd(i, Ts, f0) / 100.0) ** 2)


def compensation_accuracy(q_g, q_L):
    """eta_Q = (1 - int|Q_g| / int|Q_L|) x 100 % (Eq. 11)."""
    return 100.0 * (1.0 - np.sum(np.abs(q_g)) / max(np.sum(np.abs(q_L)), 1e-9))


def dc_ripple(vdc, vref):
    """(max - min) / (2 V_dc*) x 100 % (Eq. 12)."""
    vdc = np.asarray(vdc)
    return 100.0 * (vdc.max() - vdc.min()) / (2.0 * vref)


def recovery_time(err, Ts, t_d, tol, hold):
    """Time from t_d until ||e||_inf stays below tol for `hold` seconds (Eq. 13). err: (T,) array."""
    err = np.asarray(err)
    k0 = int(round(t_d / Ts))
    kh = max(1, int(round(hold / Ts)))
    ok = err <= tol
    for k in range(k0, len(err) - kh):
        if ok[k:k + kh].all():
            return (k - k0) * Ts
    return np.nan


def switching_summary(S_hist, e_sw_hist):
    S = np.asarray(S_hist)
    events = int(np.abs(np.diff(S, axis=0)).sum())
    return events, float(np.sum(e_sw_hist))
