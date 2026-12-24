"""Remaining shift and movement of the state in simulations and on the 48 data sets (Figure 2, Supplementary Tables 20 to 22)."""

import os
import numpy as np
import pandas as pd
from scipy.stats import norm
from clock import _advance, play, progress
from common import RESULTS
from data import SETS, load

EPS = 0.05


def movement_at_rest(z, n=4_000_000, seed=0):
    """Movement of the state per step for normal noise with an s.d. of 1 and the half-width z. The first half of the series is
    the approach to the stationary state"""
    e = np.random.RandomState(seed).randn(1, 1, n)
    y = play(e, np.full((1, 1), float(z)))[0, 0]
    return np.abs(np.diff(y[n // 2 :])).mean()


def bound(z):
    """Coefficient of the number of steps in equation (3)"""
    return 4 * (norm.pdf(z) - z * norm.sf(z))


def random_signal(rng, u):
    """Sum of eight sine waves at the times u"""
    k = np.arange(1, 9)
    a, p = rng.randn(8) / np.sqrt(k), rng.rand(8) * 2 * np.pi
    return (a[:, None] * np.sin(2 * np.pi * k[:, None] * u[None] + p[:, None])).sum(0)


def mean_step(d, q):
    """Expected value of |d + e| for normal e with the s.d. q"""
    return q * np.sqrt(2 / np.pi) * np.exp(-(d**2) / (2 * q**2)) + d * (1 - 2 * norm.cdf(-d / q)) if q > 0 else d


def random_progress(rng, g):
    return progress(np.interp(g, np.linspace(0, 1, 6), np.exp(rng.randn(6))))


def remaining_shift(T, noise, h, seed):
    """Remaining shift in one simulation and, for the path length clock, the approximation with expected steps"""
    rng = np.random.RandomState(seed)
    t, fine_grid = np.linspace(0, 1, T), np.linspace(0, 1, 4097)
    changed = np.interp(t, fine_grid, random_progress(rng, fine_grid))
    s = rng.randint(1 << 30)
    sd = random_signal(np.random.RandomState(s), np.linspace(0, 1, 20001)).std()
    signal = lambda u: random_signal(np.random.RandomState(s), u) / sd
    H = np.full((1, 1), float(h))
    D = np.abs(t - changed).mean()

    def shift(S):
        a, b = [q / q[-1] for q in S]
        return np.abs(b - np.interp(changed, t, a)).mean() / D

    simulated = shift(
        [_advance(play((signal(u) + noise * rng.randn(T))[None, None], H), np.ones(1), EPS)[0] for u in (t, changed)]
    )
    if h:
        return simulated, np.nan
    S = []
    for u in (t, changed):
        d = np.r_[0, mean_step(np.abs(np.diff(signal(u))), np.sqrt(2) * noise)]
        delta = EPS * d.sum() / (T - 1)
        S.append(np.cumsum(d + delta) - delta)
    return simulated, shift(S)


def remaining_shift_data_sets(noise, limit=60):
    rows = []
    for name in SETS:
        X = load(name, 0)[2][:limit]
        rng = np.random.RandomState(0)
        T = X.shape[2]
        g = np.linspace(0, 1, T)
        sd = X.std((0, 2)) + 1e-8
        P = np.stack([random_progress(rng, g) for _ in X])
        Z = np.stack([[np.interp(p, g, c) for c in x] for x, p in zip(X, P)])
        X, Z = [q + noise * sd[None, :, None] * rng.randn(*q.shape) for q in (X, Z)]
        D = np.abs(P - g).mean(1)
        for clock, h in (("arc", 0.0), ("fine", 0.05), ("coarse", 0.4)):
            S = [_advance(play(q, np.broadcast_to(h * sd, q.shape[:2]).copy()), sd, EPS) for q in (X, Z)]
            S = [q / q[:, -1:] for q in S]
            shift = [np.abs(b - np.interp(p, g, a)).mean() / d for a, b, p, d in zip(*S, P, D)]
            rows.append(dict(data=name, noise=noise, clock=clock, remaining=float(np.mean(shift))))
    return rows


if __name__ == "__main__":
    os.makedirs(RESULTS, exist_ok=True)
    z = np.arange(0, 5.01, 0.25)
    rest = pd.DataFrame(dict(z=z, measured=[movement_at_rest(a) for a in z], bound=bound(z)))
    rest.to_csv(os.path.join(RESULTS, "noise_at_rest_simulations.csv"), index=False)
    rows = []
    for noise in (0.0, 0.02, 0.05, 0.1, 0.2):
        for h in (0.0, 0.05, 0.1, 0.2, 0.4):
            for T in (100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000, 100000):
                v = np.array([remaining_shift(T, noise, h, seed) for seed in range(40)])
                lo, hi = np.quantile(v[:, 0], (0.1, 0.9))
                rows.append(dict(sigma=noise, h=h, T=T, remaining=v[:, 0].mean(), lo=lo, hi=hi, theory=v[:, 1].mean()))
    pd.DataFrame(rows).to_csv(os.path.join(RESULTS, "remaining_shift_simulations.csv"), index=False)
    rows = remaining_shift_data_sets(0.0) + remaining_shift_data_sets(0.2)
    pd.DataFrame(rows).to_csv(os.path.join(RESULTS, "remaining_shift_data_sets.csv"), index=False)
