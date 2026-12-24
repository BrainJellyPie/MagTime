"""Variants of DTW, normalized duration, three ordinary clocks and pen gestures with noise (Table 2, Supplementary Tables 8, 10, 11 and 12).

dtw_pen, dtw_benchmark, dtw_durations    1NN-DTW with an unlimited window, 1NN-DTW with a selected window and 1NN-ADTW with a
                                         selected penalty (recordings of different durations: unlimited window only)
length_pen, length_durations             every recording resampled from the start to the end of the movement
noise_pen                                pen gestures with noise of 0.2 s.d. in the training and the test series
three_clocks                             MagTime with three ordinary clocks, whose features have different random numbers
usage: python analysis_dtw_duration_noise.py part[,part]"""

import os
import sys
import numpy as np
import numba as nb
import baselines
from analysis_pen_and_durations import SPEEDS, duration_split, pen_gestures, pen_series, pen_split, pen_window
from analysis_stroke_recognizers import DollarOne
from common import PREDICTIONS, conditions, exists, save
from data import DURATIONS, SETS, SUBSET, load, recordings, resample
from magtime import MagTimeClassifier

WINDOWS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0)


@nb.njit(cache=True, fastmath=True)
def elastic_distance(a, b, window, penalty, best):
    """Squared elastic distance of two series (channels, samples) with a window (samples) and an added cost for every warping step"""
    c, n = a.shape
    m = b.shape[1]
    previous = np.full(m + 1, np.inf)
    current = np.full(m + 1, np.inf)
    previous[0] = 0.0
    for i in range(n):
        current[:] = np.inf
        lowest = np.inf
        for j in range(max(0, i - window), min(m, i + window + 1)):
            d = 0.0
            for k in range(c):
                d += (a[k, i] - b[k, j]) ** 2
            v = d + min(previous[j], previous[j + 1] + penalty, current[j] + penalty)
            current[j + 1] = v
            if v < lowest:
                lowest = v
        if lowest >= best:
            return np.inf
        previous, current = current, previous
    return previous[m]


@nb.njit(cache=True, fastmath=True)
def nearest(Q, T, window, penalty, leave_one_out):
    o = np.empty(len(Q), np.int64)
    for i in range(len(Q)):
        m, k = np.inf, 0
        for j in range(len(T)):
            if leave_one_out and i == j:
                continue
            d = elastic_distance(Q[i], T[j], window, penalty, m)
            if d < m:
                m, k = d, j
        o[i] = k
    return o


class ElasticNearestNeighbor:
    def __init__(self, select=None):
        self.select = select

    def fit(self, X, y):
        self.X, self.y, L = X.astype(float).copy(), np.asarray(y), X.shape[2]
        self.window, self.penalty = L, 0.0
        accuracy = lambda w, p: np.mean(self.y[nearest(self.X, self.X, w, p, True)] == self.y)
        if self.select == "window":
            _, v = max((accuracy(int(round(v * L)), 0.0), -v) for v in WINDOWS)
            self.window = int(round(-v * L))
        if self.select == "penalty":
            rng = np.random.RandomState(0)
            i, j = rng.randint(len(X), size=(2, 4000))
            a, b = rng.randint(L, size=(2, 4000))
            q = float(np.mean(((self.X[i, :, a] - self.X[j, :, b]) ** 2).sum(1)))
            self.penalty = -max((accuracy(L, p), -p) for p in [q * (v / 10) ** 5 for v in range(1, 11)])[1]
        return self

    def predict(self, X):
        return self.y[nearest(X.astype(float).copy(), self.X, self.window, self.penalty, False)]


DTW = {
    "1NN-DTW, unlimited window": lambda: ElasticNearestNeighbor(),
    "1NN-DTW, selected window": lambda: ElasticNearestNeighbor("window"),
    "1NN-ADTW, selected penalty": lambda: ElasticNearestNeighbor("penalty"),
}
NORMALIZED = ("KG-MTP+", "MultiRocket-Hydra+", "1NN-DTW")


def evaluate(names, make, A, ya, tests):
    path = os.path.join(PREDICTIONS, "dtw_duration_noise", "__".join(str(n) for n in names))
    if exists(path):
        return
    model = make().fit(A, ya)
    out = {}
    for c, (X, y) in tests.items():
        out["p_" + c], out["y_" + c] = np.asarray(model.predict(X)).astype(str), np.asarray(y).astype(str)
    save(path, conds=list(tests), selected=[getattr(model, "window", 0), getattr(model, "penalty", 0.0)], **out)


def normalized_durations(name, train):
    """The recordings of duration_split, each resampled from the start to the end to the same number of samples"""
    A, ya, B, yb, da, db = duration_split(name, 0, train)
    L = A.shape[2]
    (P, p), (Q, q) = recordings(name)
    X, y = P + Q, np.concatenate([p, q])
    d = np.array([x.shape[1] for x in X])
    ok = d >= 8
    g = np.linspace(0, int(np.quantile(d[ok], 0.95)) - 1, L)
    source = {}  # recording of every series
    for i in np.where(ok)[0]:
        source.setdefault((y[i], d[i], np.round(np.interp(g, np.arange(d[i]), X[i][0]), 9).tobytes()), i)
    series = lambda Z, yz, dz: np.stack(
        [resample(X[source[(c, n, np.round(z[0], 9).tobytes())]], L) for z, c, n in zip(Z, yz, dz)]
    )
    return series(A, ya, da), ya, series(B, yb, db), yb


def pen_methods(seed):
    M = baselines.methods(seed)
    return {
        "MagTime": lambda: MagTimeClassifier(seed=seed),
        "Path length variant": lambda: MagTimeClassifier(clocks=(None, 0.0), seed=seed),
        "Ordinary clock only": lambda: MagTimeClassifier(clocks=(None,), seed=seed),
        "$1 recognizer": DollarOne,
    } | {name: M[name] for name in ("Path signature", "1NN-DTW", "MultiRocket-Hydra+", "KG-MTP+", "RDST+")}


def pen(part):
    G = pen_gestures()
    duration, window = pen_window(G)
    if part == "length_pen":
        X = np.stack([pen_series(g[3], min(max(d, 0.01), window)) for g, d in zip(G, duration)])
    else:
        X = np.stack([pen_series(g[3], window) for g in G])
    for seed in range(5):
        for speed in SPEEDS:
            A, ya, tests = pen_split(G, X, seed, speed)
            if part == "dtw_pen":
                for name, make in DTW.items():
                    evaluate(("pen", name, speed, seed), make, A, ya, tests)
            if part == "length_pen":
                M = baselines.methods(seed)
                for name in NORMALIZED:
                    evaluate(("pen", name + ", normalized duration", speed, seed), M[name], A, ya, tests)
                evaluate(("pen", "MagTime, normalized duration", speed, seed), lambda: MagTimeClassifier(seed=seed), A, ya, tests)
            if part == "noise_pen":
                sd = A.std((0, 2))[None, :, None]
                rng = np.random.RandomState(70 + seed)
                noisy = lambda Z: Z + 0.2 * sd * rng.randn(*Z.shape)
                A = noisy(A)
                tests = {s: (noisy(B), yb) for s, (B, yb) in tests.items()}
                for name, make in pen_methods(seed).items():
                    evaluate(("pen", name + ", noise", speed, seed), make, A, ya, tests)


if __name__ == "__main__":
    for part in sys.argv[1].split(","):
        if part.endswith("_pen"):
            pen(part)
        if part in ("dtw_benchmark", "three_clocks"):
            for name in SETS if part == "dtw_benchmark" else SUBSET:
                A, ya, B, yb = load(name, 0)
                tests = {c: (X, yb) for c, X in conditions(B, 0).items()}
                three = {"Three ordinary clocks": lambda: MagTimeClassifier(clocks=(None, None, None), seeds=(0, 101, 202))}
                for method, make in (DTW if part == "dtw_benchmark" else three).items():
                    evaluate(("benchmark", method, name, 0), make, A, ya, tests)
        if part in ("dtw_durations", "length_durations"):
            for name in DURATIONS:
                for train in ("short", "long"):
                    if part == "dtw_durations":
                        A, ya, B, yb, _, _ = duration_split(name, 0, train)
                        M = {"1NN-DTW, unlimited window": DTW["1NN-DTW, unlimited window"]}
                    else:
                        A, ya, B, yb = normalized_durations(name, train)
                        M = baselines.methods(0)
                        M = {m + ", normalized duration": M[m] for m in NORMALIZED} | {
                            "MagTime, normalized duration": lambda: MagTimeClassifier()
                        }
                    for method, make in M.items():
                        evaluate(("durations", method, name, train), make, A, ya, {"other": (B, yb)})
