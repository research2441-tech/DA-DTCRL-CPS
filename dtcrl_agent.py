"""Difficulty-aware distributional twin-critic agent (Section 4 of the paper).

State   s_t = [h_t, D_t, e_t]  with h_t = T_phi(X_t)            (Eqs. 16-17)
Action  a_t = lambda(t) = softmax(A_theta(s_t))                   (Eqs. 18-19)
Critics N-quantile return distributions theta_{m,i}(s, a), m=1,2 (Eq. 21)
Target  y_i = r + gamma * min_m theta^-_{m,i}(s', A^-(s'))         (Eq. 21)
Loss    quantile Huber loss                                       (Eq. 22)
Actor   maximise E[ mean_i min_m theta_{m,i}(s, A(s)) ]           (Eq. 23)

Ablation switches: n_quantiles=1 (expected-value critic), twin=False (single critic).
"""
import copy
import numpy as np
import autograd.numpy as anp
from autograd import grad
from autograd.misc import flatten
from nets import init_tcn, tcn, init_mlp, mlp, Adam

N_OBJ = 5


def softmax(z):
    z = z - anp.max(z, axis=-1, keepdims=True)
    ez = anp.exp(z)
    return ez / anp.sum(ez, axis=-1, keepdims=True)


class ReplayBuffer:
    def __init__(self, capacity, L, C, rng):
        self.cap, self.n, self.i, self.rng = capacity, 0, 0, rng
        self.X = np.zeros((capacity, L, C), np.float32); self.X2 = np.zeros_like(self.X)
        self.D = np.zeros((capacity, 1), np.float32); self.D2 = np.zeros_like(self.D)
        self.E = np.zeros((capacity, N_OBJ), np.float32); self.E2 = np.zeros_like(self.E)
        self.A = np.zeros((capacity, N_OBJ), np.float32)
        self.R = np.zeros((capacity, 1), np.float32)

    def add(self, s, a, r, s2):
        k = self.i
        self.X[k], self.D[k], self.E[k] = s
        self.X2[k], self.D2[k], self.E2[k] = s2
        self.A[k], self.R[k] = a, r
        self.i = (self.i + 1) % self.cap
        self.n = min(self.n + 1, self.cap)

    def sample(self, b):
        idx = self.rng.integers(0, self.n, size=min(b, self.n))
        f = lambda z: z[idx].astype(np.float64)
        return f(self.X), f(self.D), f(self.E), f(self.A), f(self.R), f(self.X2), f(self.D2), f(self.E2)


class DTCRLAgent:
    def __init__(self, cfg, n_channels=14, seed=0, n_quantiles=None, twin=True):
        lc = cfg["learning"]
        self.rng = np.random.default_rng(seed)
        self.N = lc["n_quantiles"] if n_quantiles is None else n_quantiles
        self.twin = twin
        self.gamma, self.tau, self.kappa = lc["discount_factor"], lc["target_tau"], lc["huber_kappa"]
        self.noise = lc["exploration_noise"]
        self.delay = lc["actor_delay"]
        self.batch = lc["batch_size"]
        F, Hd = lc["feature_dim"], lc["hidden_dim"]
        s_dim = F + 1 + N_OBJ
        n_crit = 2 if twin else 1
        self.cp = {"enc": init_tcn(self.rng, n_channels, lc["tcn_channels"], lc["tcn_kernel"], lc["tcn_layers"], F),
                   "critics": [init_mlp(self.rng, [s_dim + N_OBJ, Hd, Hd, self.N]) for _ in range(n_crit)]}
        self.ap = init_mlp(self.rng, [s_dim, Hd, Hd, N_OBJ])
        self.cp_t, self.ap_t = copy.deepcopy(self.cp), copy.deepcopy(self.ap)
        self.copt, self.aopt = Adam(lc["learning_rate"]), Adam(lc["learning_rate"])
        self.tau_hat = (2 * np.arange(1, self.N + 1) - 1) / (2.0 * self.N)
        self.buffer = ReplayBuffer(lc["replay_memory"], lc["tcn_window_samples"], n_channels, self.rng)
        self.updates = 0

    # ------------------------------------------------------------------ acting
    @staticmethod
    def _state(feat, D, E):
        return anp.concatenate([feat, D, E], axis=1)

    def act(self, X, D, e, explore=False):
        feat = tcn(self.cp["enc"], X[None])
        s = self._state(feat, np.array([[D]]), np.asarray(e)[None])
        z = mlp(self.ap, s)[0]
        if explore:
            z = z + self.rng.normal(0, self.noise * 3.0, z.shape)
        return np.asarray(softmax(z))

    # ------------------------------------------------------------------ learning
    def _quantiles(self, critic, s, a):
        return mlp(critic, anp.concatenate([s, a], axis=1))

    def _critic_loss(self, cp, X, D, E, A, Y):
        s = self._state(tcn(cp["enc"], X), D, E)
        loss = 0.0
        for c in cp["critics"]:
            th = self._quantiles(c, s, A)                        # (B, N)
            if self.N == 1:
                loss = loss + anp.mean((Y - th) ** 2)            # expected-value critic (ablation)
                continue
            u = Y[:, None, :] - th[:, :, None]                   # (B, N_i, N_j)
            au = anp.abs(u)
            hub = anp.where(au <= self.kappa, 0.5 * u ** 2, self.kappa * (au - 0.5 * self.kappa))
            w = anp.abs(self.tau_hat[None, :, None] - (u < 0))
            loss = loss + anp.mean(anp.sum(anp.mean(w * hub / self.kappa, axis=2), axis=1))
        return loss

    def _actor_loss(self, ap, s, critics):
        a = softmax(mlp(ap, s))
        qs = [self._quantiles(c, s, a) for c in critics]
        q = qs[0] if len(qs) == 1 else anp.minimum(qs[0], qs[1])
        return -anp.mean(q)

    def update(self):
        if self.buffer.n < max(32, self.batch // 4):
            return None
        X, D, E, A, R, X2, D2, E2 = self.buffer.sample(self.batch)
        # Bellman target (Eq. 21): element-wise minimum over the twin target critics
        s2 = self._state(tcn(self.cp_t["enc"], X2), D2, E2)
        a2 = np.asarray(softmax(mlp(self.ap_t, s2)))
        q2 = [np.asarray(self._quantiles(c, s2, a2)) for c in self.cp_t["critics"]]
        q2 = q2[0] if len(q2) == 1 else np.minimum(q2[0], q2[1])
        if self.N == 1:
            q2 = q2.mean(1, keepdims=True)
        Y = R + self.gamma * q2
        flat, unflat = flatten(self.cp)
        g = grad(lambda f: self._critic_loss(unflat(f), X, D, E, A, Y))(flat)
        self.cp = unflat(self.copt.step(flat, g))
        self.updates += 1
        if self.updates % self.delay == 0:
            s = np.asarray(self._state(tcn(self.cp["enc"], X), D, E))
            fa, unfa = flatten(self.ap)
            ga = grad(lambda f: self._actor_loss(unfa(f), s, self.cp["critics"]))(fa)
            self.ap = unfa(self.aopt.step(fa, ga))
            self._soft_update()
        return float(self._critic_loss(self.cp, X, D, E, A, Y))

    def _soft_update(self):
        for src, dst in ((self.cp, "cp_t"), (self.ap, "ap_t")):
            fs, _ = flatten(src)
            ft, unf = flatten(getattr(self, dst))
            setattr(self, dst, unf((1 - self.tau) * ft + self.tau * fs))

    # ------------------------------------------------------------------ persistence
    def save(self, path):
        fc, _ = flatten(self.cp)
        fa, _ = flatten(self.ap)
        np.savez(path, critic=fc, actor=fa, N=self.N, twin=self.twin)

    def load(self, path):
        z = np.load(path)
        _, unc = flatten(self.cp)
        _, una = flatten(self.ap)
        self.cp, self.ap = unc(z["critic"]), una(z["actor"])
        self.cp_t, self.ap_t = copy.deepcopy(self.cp), copy.deepcopy(self.ap)
