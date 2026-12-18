"""Shared core for Living Brain experiments.

- VecBrain: K small neural nets (one hidden tanh layer + direct linear path), trained together with numpy.
  Each brain has up to H_MAX neurons; only the active ones work and cost power. Growth = waking more neurons.
- Caution: what a brain has lived through - ranges of its senses (fear of the new), its errors, its worst
  surprises (scar), the lowest reserve it ever came home with (comfort).
- Battery physics helpers (LiPo-like): usable fraction vs temperature, internal resistance.

Everything is vectorised over many things at once, so a fleet of hundreds can live a year in seconds.
"""
import math

import numpy as np

# ---------------- battery ----------------
USABLE = np.array([(-20, 0.65), (-10, 0.78), (0, 0.88), (10, 0.95), (25, 1.0), (60, 1.0)])


def usable_frac(t):
    return np.interp(t, USABLE[:, 0], USABLE[:, 1])


def internal_r(r0, t, health, damage_r):
    return r0 * (1 + 1.5 * (1 - health)) * damage_r * np.exp(-0.03 * (t - 25))


# ---------------- brain ----------------
class VecBrain:
    def __init__(self, k, n_in, h_max, h_start, rng, lr=0.005):
        self.k, self.n_in, self.h_max, self.rng, self.lr = k, n_in, h_max, rng, lr
        self.W1 = np.zeros((k, n_in, h_max))
        self.b1 = np.zeros((k, h_max))
        self.W2 = np.zeros((k, h_max))
        self.L = np.zeros((k, n_in))
        self.b2 = np.zeros(k)
        self.active = np.zeros(k, dtype=int)
        self.h_start = h_start
        self._params = ("W1", "b1", "W2", "L", "b2")
        self.m = {p: np.zeros_like(getattr(self, p)) for p in self._params}
        self.v = {p: np.zeros_like(getattr(self, p)) for p in self._params}
        self.t = np.zeros(k)
        self.reset(np.arange(k))

    def reset(self, ids):
        ids = np.atleast_1d(ids)
        if ids.size == 0:
            return
        self.W1[ids] = self.rng.normal(0, 0.5, (ids.size, self.n_in, self.h_max))
        self.b1[ids] = 0
        self.W2[ids] = 0
        self.W2[ids, :self.h_start] = self.rng.normal(0, 0.1, (ids.size, self.h_start))
        self.L[ids] = 0
        self.b2[ids] = 0
        self.active[ids] = self.h_start
        for p in self._params:
            self.m[p][ids] = 0
            self.v[p][ids] = 0
        self.t[ids] = 0

    def mask(self, ids):
        return (np.arange(self.h_max)[None, :] < self.active[ids][:, None]).astype(float)

    def predict(self, X, bid):
        """X (M, n_in), bid (M,) brain index of each row."""
        if self.k == 1:
            h = np.tanh(X @ self.W1[0] + self.b1[0]) * self.mask(np.zeros(1, dtype=int))[0]
            return h @ self.W2[0] + X @ self.L[0] + self.b2[0]
        h =np.tanh(np.einsum("mi,mih->mh", X, self.W1[bid]) + self.b1[bid]) * self.mask(bid)
        return (h * self.W2[bid]).sum(1) + (X * self.L[bid]).sum(1) + self.b2[bid]

    def train_step(self, X, y):
        """X (k, B, n_in), y (k, B): one Adam step for every brain on its own minibatch."""
        ids = np.arange(self.k)
        msk = self.mask(ids)[:, None, :]
        h = np.tanh(np.einsum("kbi,kih->kbh", X, self.W1) + self.b1[:, None, :]) * msk
        out = (h * self.W2[:, None, :]).sum(2) + (X * self.L[:, None, :]).sum(2) + self.b2[:, None]
        err = out - y
        B = X.shape[1]
        g = {"W2": np.einsum("kbh,kb->kh", h, err) / B,
             "b2": err.mean(1),
             "L": np.einsum("kbi,kb->ki", X, err) / B}
        dh = err[:, :, None] * self.W2[:, None, :] * (1 - h ** 2) * msk
        g["W1"] = np.einsum("kbi,kbh->kih", X, dh) / B
        g["b1"] = dh.mean(1)
        self.t += 1
        c1 = (1 - 0.9 ** self.t)
        c2 = (1 - 0.999 ** self.t)
        for p in self._params:
            self.m[p] = 0.9 * self.m[p] + 0.1 * g[p]
            self.v[p] = 0.999 * self.v[p] + 0.001 * g[p] ** 2
            shape = (-1,) + (1,) * (g[p].ndim - 1)
            step = self.lr * (self.m[p] / c1.reshape(shape)) / (np.sqrt(self.v[p] / c2.reshape(shape)) + 1e-8)
            setattr(self, p, getattr(self, p) - step)

    def grow(self, ids, k=4):
        """Wake k more neurons; they start silent (output weight 0), so nothing the brain knew breaks."""
        ids = np.atleast_1d(ids)
        self.active[ids] = np.minimum(self.active[ids] + k, self.h_max)


class Memory:
    """Ring buffer of (senses, truth) per brain, for training."""

    def __init__(self, k, cap, n_in, rng):
        self.X = np.zeros((k, cap, n_in))
        self.y = np.zeros((k, cap))
        self.n = np.zeros(k, dtype=int)
        self.pos = np.zeros(k, dtype=int)
        self.cap, self.rng = cap, rng

    def reset(self, ids):
        self.n[ids] = 0
        self.pos[ids] = 0

    def add(self, b, X, y):
        if len(X) > self.cap:
            sel = self.rng.choice(len(X), self.cap, replace=False)
            X, y = X[sel], y[sel]
        idx = (self.pos[b] + np.arange(len(X))) % self.cap
        self.X[b, idx] = X
        self.y[b, idx] = y
        self.pos[b] = (self.pos[b] + len(X)) % self.cap
        self.n[b] = min(self.cap, self.n[b] + len(X))

    def sample(self, batch):
        k = self.X.shape[0]
        idx = (self.rng.random((k, batch)) * np.maximum(self.n, 1)[:, None]).astype(int)
        return (np.take_along_axis(self.X, idx[:, :, None], 1), np.take_along_axis(self.y, idx, 1))


class Caution:
    """What each brain has lived through. Decides how big a safety margin the brain keeps."""

    def __init__(self, k, n_in, floor):
        self.k, self.floor = k, floor
        self.lo = np.full((k, n_in), np.inf)
        self.hi = np.full((k, n_in), -np.inf)
        self.errs = [[] for _ in range(k)]          # recent prediction errors
        self.surprises = [[] for _ in range(k)]     # worst error of each lived mission
        self.comfort = np.full(k, np.inf)           # lowest reserve ever come home with
        self.lived = np.zeros(k, dtype=int)

    def reset(self, ids):
        for b in np.atleast_1d(ids):
            self.lo[b], self.hi[b] = np.inf, -np.inf
            self.errs[b], self.surprises[b] = [], []
            self.comfort[b] = np.inf
            self.lived[b] = 0

    def novel(self, X, bid, skip=(0,), tol=0.02):
        """Fear of the new: any sense outside everything this brain has seen."""
        keep = [i for i in range(X.shape[1]) if i not in skip]
        lo, hi = self.lo[bid][:, keep], self.hi[bid][:, keep]
        return np.any((X[:, keep] < lo - tol) | (X[:, keep] > hi + tol), axis=1)

    def margin(self):
        """Per brain: max(floor, 1.5 x p99 error, scar, 0.85 x comfort). Scar = worst surprise while
        experience is short; with 200+ missions lived, the 99th percentile of surprises (statistics).
        Surprises are remembered for the last 2000 missions: a lone drone keeps them all its life,
        a fleet brain forgets its clumsy first days within about ten days."""
        out = np.full(self.k, self.floor)
        for b in range(self.k):
            m = [self.floor]
            if self.errs[b]:
                m.append(1.5 * np.percentile(self.errs[b], 99))
            s = self.surprises[b]
            if s:
                m.append(max(s) if len(s) < 200 else np.percentile(s, 99))
            if np.isfinite(self.comfort[b]):
                m.append(0.85 * self.comfort[b])
            out[b] = max(m)
        return out

    def live(self, b, X, errs, mission_max, landed_reserves, keep_errs=2000, keep_surprises=2000):
        if len(X):
            self.lo[b] = np.minimum(self.lo[b], X.min(0))
            self.hi[b] = np.maximum(self.hi[b], X.max(0))
        self.errs[b] = (self.errs[b] + list(errs))[-keep_errs:]
        self.surprises[b] = (self.surprises[b] + list(mission_max))[-keep_surprises:]
        if len(landed_reserves):
            self.comfort[b] = min(self.comfort[b], max(0.0, float(np.min(landed_reserves))))
        self.lived[b] += len(landed_reserves)


def hover_power(mass, rotor_area, fm=0.6, motor_eff=0.8, g=9.81, rho=1.225):
    return (mass * g) ** 1.5 / math.sqrt(2 * rho * rotor_area) / (fm * motor_eff)
