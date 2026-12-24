"""Recognizers for pen strokes and the path length variant of MagTime on the pen gestures (Table 2, Figure 5, Supplementary Table 10).

$1 recognizer   Wobbrock, Wilson and Li 2007. 64 points at equal distances along the path, a common orientation and size,
                and the mean distance of the points after a golden section search over the angle
$P recognizer   Vatavu, Anthony and Wobbrock 2012. 32 points at equal distances, compared as a point cloud without order
Protractor      Li 2010. 16 points at equal distances, compared by the cosine after the best rotation
Path length variant   MagTime with the ordinary clock and one path length clock

The recognizers have the same training and test series as the other methods. The repeated last position at the end of a
window adds no distance to the path."""

import os
import numpy as np
import numba as nb
import pandas as pd
from analysis_pen_and_durations import SPEEDS, pen_gestures, pen_series, pen_split, pen_window
from common import RESULTS
from magtime import MagTimeClassifier


@nb.njit(cache=True)
def equal_distances(p, n):
    """n points at equal distances along the path p"""
    d = np.zeros(len(p))
    for i in range(1, len(p)):
        d[i] = d[i - 1] + np.sqrt((p[i, 0] - p[i - 1, 0]) ** 2 + (p[i, 1] - p[i - 1, 1]) ** 2)
    g = np.linspace(0, d[-1], n)
    o = np.empty((n, 2))
    k = 0
    for i in range(n):
        while k < len(p) - 2 and d[k + 1] < g[i]:
            k += 1
        w = (g[i] - d[k]) / max(d[k + 1] - d[k], 1e-12)
        w = min(max(w, 0.0), 1.0)
        o[i] = (1 - w) * p[k] + w * p[k + 1]
    return o


@nb.njit(cache=True)
def rotate(p, a):
    c, s = np.cos(a), np.sin(a)
    mx, my = p[:, 0].mean(), p[:, 1].mean()
    o = np.empty_like(p)
    o[:, 0] = (p[:, 0] - mx) * c - (p[:, 1] - my) * s + mx
    o[:, 1] = (p[:, 0] - mx) * s + (p[:, 1] - my) * c + my
    return o


@nb.njit(cache=True)
def distance_at_angle(p, t, a):
    q = rotate(p, a)
    s = 0.0
    for i in range(len(q)):
        s += np.sqrt((q[i, 0] - t[i, 0]) ** 2 + (q[i, 1] - t[i, 1]) ** 2)
    return s / len(q)


@nb.njit(cache=True)
def distance_at_best_angle(p, t):
    """Golden section search between -45 and 45 degrees with a final interval of 2 degrees"""
    a, b = -np.pi / 4, np.pi / 4
    phi = 0.5 * (-1 + np.sqrt(5.0))
    x1 = phi * a + (1 - phi) * b
    f1 = distance_at_angle(p, t, x1)
    x2 = (1 - phi) * a + phi * b
    f2 = distance_at_angle(p, t, x2)
    while abs(b - a) > np.pi / 90:
        if f1 < f2:
            b, x2, f2 = x2, x1, f1
            x1 = phi * a + (1 - phi) * b
            f1 = distance_at_angle(p, t, x1)
        else:
            a, x1, f1 = x1, x2, f2
            x2 = (1 - phi) * a + phi * b
            f2 = distance_at_angle(p, t, x2)
    return min(f1, f2)


class DollarOne:
    """$1 recognizer. X: series, two channels, samples"""

    def template(self, x):
        p = equal_distances(x.T.astype(float).copy(), 64)
        c = p.mean(0)
        p = rotate(p, -np.arctan2(c[1] - p[0, 1], c[0] - p[0, 0]))
        size = np.ptp(p, axis=0)
        p = p * 250.0 / np.maximum(size, 1e-9)
        return p - p.mean(0)

    def fit(self, X, y):
        self.templates, self.y = [self.template(x) for x in X], np.asarray(y)
        return self

    def predict(self, X):
        return np.array(
            [self.y[np.argmin([distance_at_best_angle(q, t) for t in self.templates])] for q in map(self.template, X)]
        )


@nb.njit(cache=True)
def match(p, t, start):
    n = len(p)
    used = np.zeros(n, nb.boolean)
    s = 0.0
    i = start
    while True:
        m, k = 1e18, -1
        for j in range(n):
            if not used[j]:
                d = np.sqrt((p[i, 0] - t[j, 0]) ** 2 + (p[i, 1] - t[j, 1]) ** 2)
                if d < m:
                    m, k = d, j
        used[k] = True
        s += (1 - ((i - start + n) % n) / n) * m
        i = (i + 1) % n
        if i == start:
            return s


@nb.njit(cache=True)
def cloud_distance(p, t):
    n = len(p)
    m = 1e18
    for i in range(0, n, int(np.floor(n**0.5))):
        m = min(m, match(p, t, i), match(t, p, i))
    return m


class DollarP:
    """$P recognizer"""

    def template(self, x):
        p = equal_distances(x.T.astype(float).copy(), 32)
        p = (p - p.min(0)) / max(np.ptp(p, axis=0).max(), 1e-9)
        return p - p.mean(0)

    def fit(self, X, y):
        self.templates, self.y = [self.template(x) for x in X], np.asarray(y)
        return self

    def predict(self, X):
        return np.array([self.y[np.argmin([cloud_distance(q, t) for t in self.templates])] for q in map(self.template, X)])


class Protractor:
    """Protractor with the orientation of the drawing. The best rotation has a closed form"""

    def template(self, x):
        p = equal_distances(x.T.astype(float).copy(), 16)
        p = p - p.mean(0)
        a = np.arctan2(p[0, 1], p[0, 0])
        b = np.pi / 4 * np.floor((a + np.pi / 8) / (np.pi / 4))
        c, s = np.cos(b - a), np.sin(b - a)
        q = np.stack([p[:, 0] * c - p[:, 1] * s, p[:, 1] * c + p[:, 0] * s], 1)
        return q / np.linalg.norm(q)

    def fit(self, X, y):
        self.templates, self.y = np.stack([self.template(x) for x in X]), np.asarray(y)
        return self

    def predict(self, X):
        T, o = self.templates, []
        for q in map(self.template, X):
            a = (T * q[None]).sum((1, 2))
            b = (T[:, :, 0] * q[:, 1] - T[:, :, 1] * q[:, 0]).sum(1)
            o.append(np.argmax(np.sqrt(a * a + b * b)))
        return self.y[np.array(o)]


METHODS = {
    "$1 recognizer": lambda seed: DollarOne(),
    "$P recognizer": lambda seed: DollarP(),
    "Protractor": lambda seed: Protractor(),
    "Path length variant": lambda seed: MagTimeClassifier(clocks=(None, 0.0), seed=seed),
}

if __name__ == "__main__":
    G = pen_gestures()
    who = np.array([g[0] for g in G])
    _, window = pen_window(G)
    X = np.stack([pen_series(g[3], window) for g in G])
    rows = []
    for method, make in METHODS.items():
        for seed in range(5):
            for speed in SPEEDS:
                A, ya, tests = pen_split(G, X, seed, speed)
                _, _, index = pen_split(G, np.arange(len(G)), seed, speed)
                model = make(seed).fit(A, ya)
                for s, (B, yb) in tests.items():
                    correct = np.asarray(model.predict(B)).astype(str) == yb
                    w = who[index[s][0]]
                    for p in np.unique(w):
                        n = w == p
                        rows.append(
                            dict(
                                method=method,
                                trained=speed,
                                tested=s,
                                seed=seed,
                                participant=p,
                                right=int(correct[n].sum()),
                                n=int(n.sum()),
                            )
                        )
    pd.DataFrame(rows).to_csv(os.path.join(RESULTS, "pen_strokes.csv"), index=False)
