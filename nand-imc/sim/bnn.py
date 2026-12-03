"""
Tiny binarized neural network (weights and activations in {-1,+1}) with
noise-aware training, in plain numpy.

Network:  x (+-1, n_in) -> [XNOR-popcount] -> BN -> sign -> h (+-1, n_hid)
                        -> [XNOR-popcount] -> + bias -> argmax

Deployment form (what the NAND + controller executes) uses integers only:
  hidden:  h_j = +1 if s_j * (dot_j) >= theta_j else -1   (s_j = +-1)
  output:  score_k = dot_k + b_k ; class = argmax
where dot = sum_i x_i * W_ij is exactly what the NAND layer returns.
The sign flip s_j is folded into the stored weights (W[:, j] *= s_j), so the
array only ever sees +-1 weights and the controller only compares.

Noise-aware training: during the forward pass we add the same kind of
error the analog readout makes, i.e. Gaussian noise on each dot product
with variance (groups * sigma_group^2), plus random weight-sign flips with
probability p_flip (stuck / disturbed cells). sigma_group is measured on
the (simulated or real) chip with NandBinaryLayer.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


# --------------------------------------------------------------------------
# Data: sklearn's 8x8 digits (bundled with sklearn, no download)
# --------------------------------------------------------------------------
def load_digits_binary(size: int = 4, classes=(0, 1, 2, 3), seed: int = 0,
                       thresh: float = 5.0):
    from sklearn.datasets import load_digits
    d = load_digits()
    X, y = d.images, d.target
    keep = np.isin(y, classes)
    X, y = X[keep], y[keep]
    if size == 4:
        X = X.reshape(-1, 4, 2, 4, 2).mean(axis=(2, 4))
    X = np.where(X.reshape(len(X), -1) > thresh, 1, -1).astype(np.int8)
    y = np.searchsorted(np.array(classes), y)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    cut = int(0.75 * len(X))
    return (X[idx[:cut]], y[idx[:cut]]), (X[idx[cut:]], y[idx[cut:]])


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
def _sign(a):
    return np.where(a >= 0, 1.0, -1.0)


@dataclass
class DeployedBNN:
    W1: np.ndarray      # (n_in, n_hid) +-1, sign-flips folded in
    theta: np.ndarray   # (n_hid,) integer thresholds
    W2: np.ndarray      # (n_hid, n_out) +-1
    b2: np.ndarray      # (n_out,) integer biases

    @property
    def n_params(self):
        return self.W1.size + self.W2.size

    def hidden(self, dot1):
        return np.where(dot1 >= self.theta, 1, -1)

    def predict_from_dots(self, dot2):
        return np.argmax(dot2 + self.b2, axis=-1)

    def forward_int(self, X):
        """Reference integer inference on the CPU (the ground truth)."""
        h = self.hidden(X @ self.W1)
        return self.predict_from_dots(h @ self.W2)


class BNN:
    def __init__(self, n_in, n_hid, n_out, seed=0, out_scale=None):
        r = np.random.default_rng(seed)
        self.rng = r
        self.W1 = r.uniform(-1, 1, (n_in, n_hid)) * 0.5
        self.W2 = r.uniform(-1, 1, (n_hid, n_out)) * 0.5
        self.gamma = np.ones(n_hid)
        self.beta = np.zeros(n_hid)
        self.b2 = np.zeros(n_out)
        self.out_scale = out_scale if out_scale else 1.0 / np.sqrt(n_hid)
        self.run_mu = np.zeros(n_hid)
        self.run_var = np.ones(n_hid) * n_in
        self._adam = {}

    # ---- training ------------------------------------------------------------
    def _forward(self, X, train, noise_sigma, p_flip):
        r = self.rng
        Wb1, Wb2 = _sign(self.W1), _sign(self.W2)
        if train and p_flip > 0:
            Wb1 = Wb1 * np.where(r.random(Wb1.shape) < p_flip, -1, 1)
            Wb2 = Wb2 * np.where(r.random(Wb2.shape) < p_flip, -1, 1)
        z1 = X @ Wb1
        if train and noise_sigma[0] > 0:
            z1 = z1 + r.normal(0, noise_sigma[0], z1.shape)
        if train:
            mu, var = z1.mean(0), z1.var(0) + 1e-3
            self.run_mu = 0.9 * self.run_mu + 0.1 * mu
            self.run_var = 0.9 * self.run_var + 0.1 * var
        else:
            mu, var = self.run_mu, self.run_var
        zh = (z1 - mu) / np.sqrt(var)
        a1 = self.gamma * zh + self.beta
        h = _sign(a1)
        z2 = h @ Wb2
        if train and noise_sigma[1] > 0:
            z2 = z2 + r.normal(0, noise_sigma[1], z2.shape)
        logits = z2 * self.out_scale + self.b2
        cache = (X, Wb1, Wb2, z1, mu, var, zh, a1, h)
        return logits, cache

    def _step(self, name, param, grad, lr, t):
        m, v = self._adam.get(name, (np.zeros_like(param), np.zeros_like(param)))
        m = 0.9 * m + 0.1 * grad
        v = 0.999 * v + 0.001 * grad ** 2
        self._adam[name] = (m, v)
        mh, vh = m / (1 - 0.9 ** t), v / (1 - 0.999 ** t)
        return param - lr * mh / (np.sqrt(vh) + 1e-8)

    def fit(self, X, y, epochs=300, batch=64, lr=0.01, noise_sigma=(0.0, 0.0),
            p_flip=0.0, verbose=False):
        n = len(X)
        t = 0
        for ep in range(epochs):
            idx = self.rng.permutation(n)
            for k in range(0, n, batch):
                b = idx[k:k + batch]
                xb, yb = X[b].astype(float), y[b]
                logits, (xx, Wb1, Wb2, z1, mu, var, zh, a1, h) = \
                    self._forward(xb, True, noise_sigma, p_flip)
                # softmax cross-entropy
                logits = logits - logits.max(1, keepdims=True)
                pr = np.exp(logits); pr /= pr.sum(1, keepdims=True)
                d = pr; d[np.arange(len(yb)), yb] -= 1; d /= len(yb)
                g_b2 = d.sum(0)
                dz2 = d * self.out_scale
                g_W2 = h.T @ dz2 * (np.abs(self.W2) <= 1)          # STE
                dh = dz2 @ Wb2.T
                da1 = dh * (np.abs(a1) <= 1)                         # STE (hardtanh)
                g_gamma = (da1 * zh).sum(0)
                g_beta = da1.sum(0)
                dzh = da1 * self.gamma
                m = len(yb)
                dz1 = (dzh - dzh.mean(0) - zh * (dzh * zh).mean(0)) / np.sqrt(var)
                g_W1 = xx.T @ dz1 * (np.abs(self.W1) <= 1)
                t += 1
                self.W1 = np.clip(self._step("W1", self.W1, g_W1, lr, t), -1, 1)
                self.W2 = np.clip(self._step("W2", self.W2, g_W2, lr, t), -1, 1)
                self.gamma = self._step("g", self.gamma, g_gamma, lr, t)
                self.beta = self._step("b", self.beta, g_beta, lr, t)
                self.b2 = self._step("b2", self.b2, g_b2, lr, t)
            if verbose and ep % 50 == 0:
                print(f"epoch {ep:4d} train acc {self.accuracy(X, y):.3f}")
        return self

    def predict(self, X):
        logits, _ = self._forward(X.astype(float), False, (0, 0), 0)
        return logits.argmax(1)

    def accuracy(self, X, y):
        return float((self.predict(X) == y).mean())

    # ---- export to integer deployment form ----------------------------------
    def deploy(self) -> DeployedBNN:
        """Fold BatchNorm into integer thresholds and sign flips.

        a1 = gamma * (z - mu)/sd + beta >= 0
          gamma > 0:  z >= mu - beta*sd/gamma          -> threshold on z
          gamma < 0:  -z >= -(mu - beta*sd/gamma)      -> flip column sign
        z is an integer with the parity of n_in, so the threshold is rounded
        up to the next integer.
        """
        W1 = _sign(self.W1).astype(np.int64)
        sd = np.sqrt(self.run_var)
        g = np.where(np.abs(self.gamma) < 1e-9, 1e-9, self.gamma)
        cut = self.run_mu - self.beta * sd / g
        s = np.where(g >= 0, 1, -1)
        W1 = W1 * s
        theta = np.ceil(s * cut - 1e-9).astype(np.int64)
        W2 = _sign(self.W2).astype(np.int64)
        b2 = np.round(self.b2 / self.out_scale).astype(np.int64)
        return DeployedBNN(W1, theta, W2, b2)


def train_best(X, y, n_hid, n_out, seeds=5, **fit_kw):
    """Tiny BNNs are seed-sensitive: train several, keep the best on the
    TRAINING set (the test set is never used for selection)."""
    out_scale = fit_kw.pop("out_scale", None)
    best, best_acc = None, -1.0
    for s in range(seeds):
        m = BNN(X.shape[1], n_hid, n_out, seed=s, out_scale=out_scale).fit(X, y, **fit_kw)
        acc = float((m.deploy().forward_int(X) == y).mean())
        if acc > best_acc:
            best, best_acc = m, acc
    return best
