"""Magnetic clocks (equations (1) and (2) of the paper) and changes of speed.

State     y(t_i) = max(x(t_i) - h, min(x(t_i) + h, y(t_{i-1})))
Step      ds_i = |y(t_i) - y(t_{i-1})| + delta,  delta = eps * mean of |dy|
Reading   the signal at equal steps of the cumulative sum of ds

Arrays with series have the axes (series, channels, samples)."""

import numpy as np
import numba as nb


@nb.njit(cache=True)
def play(X, H):
    """State of every channel. H: half-width of the tolerance band, axes (series, channels)"""
    n, c, T = X.shape
    Y = np.empty_like(X)
    for i in range(n):
        for j in range(c):
            y = X[i, j, 0]
            h = H[i, j]
            for t in range(T):
                x = X[i, j, t]
                if x > y + h:
                    y = x - h
                elif x < y - h:
                    y = x + h
                Y[i, j, t] = y
    return Y


@nb.njit(cache=True)
def _advance(Y, sd, eps):
    n, c, T = Y.shape
    S = np.zeros((n, T))
    for i in range(n):
        d = np.zeros(T)
        for t in range(1, T):
            a = 0.0
            for j in range(c):
                a += ((Y[i, j, t] - Y[i, j, t - 1]) / sd[j]) ** 2
            d[t] = np.sqrt(a)
        # the small number keeps the clock increasing for a constant state
        delta = eps * d.sum() / max(T - 1, 1) + 1e-9
        for t in range(1, T):
            S[i, t] = S[i, t - 1] + d[t] + delta
    return S


@nb.njit(cache=True)
def _read(X, S, L):
    """Linear interpolation of every channel at L equally spaced values of the clock S"""
    n, c, T = X.shape
    Z = np.empty((n, c, L))
    for i in range(n):
        k = 0
        end = S[i, T - 1]
        for l in range(L):
            g = end * l / (L - 1)
            while k < T - 2 and S[i, k + 1] < g:
                k += 1
            w = (g - S[i, k]) / (S[i, k + 1] - S[i, k])
            w = min(max(w, 0.0), 1.0)
            for j in range(c):
                Z[i, j, l] = (1 - w) * X[i, j, k] + w * X[i, j, k + 1]
    return Z


def scale(X):
    """Standard deviation of every channel over all samples of all series"""
    return X.std(axis=(0, 2)) + 1e-8


def advance(X, h, sd=None, eps=0.05):
    """Sum of the steps of the clock up to every sample. h: half-width in units of sd"""
    X = np.asarray(X, np.float64)
    sd = scale(X) if sd is None else sd
    return _advance(play(X, np.broadcast_to(h * sd, X.shape[:2]).copy()), sd, eps)


def magnetic_time(X, h, sd=None, eps=0.05, L=None):
    """Reading of the clock: every channel at equal steps of magnetic time"""
    X = np.asarray(X, np.float64)
    return _read(X, advance(X, h, sd, eps), L or X.shape[2])


def _resample(X, P):
    n, c, T = X.shape
    Z = np.empty_like(X)
    g = np.linspace(0, 1, T)
    for i in range(n):
        for j in range(c):
            Z[i, j] = np.interp(P[i], g, X[i, j])
    return Z


def progress(v):
    """Normalized integral of the speed v"""
    p = np.r_[0, np.cumsum((v[1:] + v[:-1]) / 2)]
    return p / p[-1]


def warp(X, rng, strength, points=6):
    """Smooth random change of speed. The log speed at six points in time is normal with the s.d. `strength`"""
    T = X.shape[2]
    g = np.linspace(0, 1, T)
    q = np.linspace(0, 1, points)
    return _resample(X, [progress(np.interp(g, q, np.exp(strength * rng.randn(points)))) for _ in range(len(X))])


def warp_kind(X, rng, kind, ratio):
    """Pauses, bursts, periodic changes and ramps of the speed

    pause      one to three pauses at random positions with 0.1% of the speed in the rest of the series
    burst      30% of the series with `ratio` times the speed in the rest of the series
    periodic   the log speed follows a sine wave with 1.5 to 4 periods
    ramp       the log speed increases or decreases linearly"""
    n, c, T = X.shape
    g = np.linspace(0, 1, T)
    P = []
    for _ in range(n):
        if kind == "pause":
            v = np.ones(T)
            k = rng.randint(1, 4)
            w = (1 - 1 / ratio) / k
            for a in np.sort(rng.rand(k)) * (1 - w):
                v[(g >= a) & (g < a + w)] = 1e-3
        elif kind == "burst":
            v = np.ones(T)
            w = 0.3
            a = rng.rand() * (1 - w)
            v[(g >= a) & (g < a + w)] = ratio
        elif kind == "periodic":
            v = np.exp(np.log(ratio) / 2 * np.sin(2 * np.pi * (rng.uniform(1.5, 4) * g + rng.rand())))
        elif kind == "ramp":
            v = np.exp(np.log(ratio) * (g if rng.rand() < 0.5 else 1 - g))
        P.append(progress(v))
    return _resample(X, P)
