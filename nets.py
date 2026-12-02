"""Small neural-network toolkit on top of `autograd` (no GPU framework needed).

Provides the causal dilated temporal convolutional encoder (Eq. 15), fully connected
networks for the actor and the quantile critics, and an Adam optimiser.
"""
import autograd.numpy as anp
import numpy as np


def _init_lin(rng, n_in, n_out):
    return [rng.normal(0, np.sqrt(2.0 / n_in), (n_in, n_out)), np.zeros(n_out)]


def init_mlp(rng, sizes):
    return [_init_lin(rng, a, b) for a, b in zip(sizes[:-1], sizes[1:])]


def mlp(params, x):
    for k, (W, b) in enumerate(params):
        x = anp.dot(x, W) + b
        if k < len(params) - 1:
            x = anp.maximum(x, 0.0) + 0.01 * anp.minimum(x, 0.0)  # leaky ReLU
    return x


def init_tcn(rng, c_in, channels, kernel, layers, out_dim):
    p = {"inp": _init_lin(rng, c_in, channels), "layers": [], "out": _init_lin(rng, channels, out_dim)}
    for _ in range(layers):
        p["layers"].append([rng.normal(0, np.sqrt(2.0 / (channels * kernel)), (kernel, channels, channels)),
                            np.zeros(channels)])
    return p


def _shift(Y, s):
    """Causal shift along time: y[t] <- y[t - s] (zero padded)."""
    if s == 0:
        return Y
    B, L, C = Y.shape
    if s >= L:
        return anp.zeros_like(Y)
    return anp.concatenate([anp.zeros((B, s, C)), Y[:, :L - s, :]], axis=1)


def tcn(params, X):
    """X: (B, L, C_in) -> features (B, out_dim).  y^(l)_t = sigma(sum_i W_i y^(l-1)_{t - d_l i} + b) + y^(l-1)_t."""
    W0, b0 = params["inp"]
    Y = anp.tanh(anp.einsum("blc,cd->bld", X, W0) + b0)
    for l, (Wk, b) in enumerate(params["layers"]):
        d = 2 ** l
        acc = 0.0
        for i in range(Wk.shape[0]):
            acc = acc + anp.einsum("blc,cd->bld", _shift(Y, d * i), Wk[i])
        Y = anp.tanh(acc + b) + Y
    Wo, bo = params["out"]
    return anp.tanh(anp.dot(Y[:, -1, :], Wo) + bo)


class Adam:
    def __init__(self, lr, b1=0.9, b2=0.999, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps
        self.m = None
        self.v = None
        self.t = 0

    def step(self, flat_params, flat_grad):
        if self.m is None:
            self.m = np.zeros_like(flat_params)
            self.v = np.zeros_like(flat_params)
        self.t += 1
        g = np.clip(flat_grad, -10, 10)
        self.m = self.b1 * self.m + (1 - self.b1) * g
        self.v = self.b2 * self.v + (1 - self.b2) * g * g
        mh = self.m / (1 - self.b1 ** self.t)
        vh = self.v / (1 - self.b2 ** self.t)
        return flat_params - self.lr * mh / (np.sqrt(vh) + self.eps)
