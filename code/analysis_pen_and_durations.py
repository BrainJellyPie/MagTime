"""Pen gestures at three drawing speeds and recordings of different durations (Table 2, Figure 5).

pen         16 shapes drawn slowly, at medium speed and fast. Training with five participants at one speed
            (five drawings of each shape), test with the other participants at all speeds (20 drawings of each shape)
durations   16 data sets. Training with the shorter half of the recordings of each class and test with the longer half,
            and the reverse
Every series is a window of fixed length that starts with the movement. After the end of the movement, the last value is repeated.
usage: python analysis_pen_and_durations.py [pen,durations]"""

import glob
import os
import re
import sys
import time
import xml.etree.ElementTree as ET
import numpy as np
import baselines
from common import PREDICTIONS, exists, save
from data import DATA, DURATIONS, recordings
from magtime import MagTimeClassifier

SPEEDS = ["slow", "medium", "fast"]


def methods(seed):
    """15 baseline methods, MagTime and MagTime with the ordinary clock only"""
    M = {name: make for name, make in baselines.methods(seed).items() if name not in ("MiniRocket", "Hydra")}
    return M | {
        "MagTime": lambda: MagTimeClassifier(seed=seed),
        "Ordinary clock only": lambda: MagTimeClassifier(clocks=(None,), seed=seed),
    }


def pen_gestures():
    """List of (participant, speed, shape, array of x, y and time in ms). As in the original study, participant 1, who took part
    in the pilot test of that study, is not included"""
    cache = os.path.join(DATA, "cache", "pen.npz")
    if not os.path.exists(cache):
        G = []
        for f in sorted(glob.glob(os.path.join(DATA, "pen", "logs", "*", "*", "*.xml"))):
            points = ET.fromstring(open(f, encoding="utf-8-sig").read())
            participant = int(re.findall(r"s(\d+)", f.split(os.sep)[-3])[0])
            if participant > 1:
                shape = re.sub(r"\d+$", "", os.path.basename(f)[:-4])
                G.append((participant, f.split(os.sep)[-2], shape, np.array([[float(p.get(k)) for k in "XYT"] for p in points])))
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        np.savez_compressed(
            cache,
            who=[g[0] for g in G],
            speed=[g[1] for g in G],
            shape=[g[2] for g in G],
            off=np.r_[0, np.cumsum([len(g[3]) for g in G])],
            v=np.concatenate([g[3] for g in G]),
        )
    z = np.load(cache)
    v = z["v"]
    return [
        (int(a), str(b), str(k), v[i:j]) for a, b, k, i, j in zip(z["who"], z["speed"], z["shape"], z["off"][:-1], z["off"][1:])
    ]


def pen_window(G):
    """Duration of every gesture (s) and the window, the 95th percentile rounded up to the next half second"""
    duration = np.array([(g[3][-1, 2] - g[3][0, 2]) / 1000 for g in G])
    return duration, float(np.ceil(np.quantile(duration, 0.95) * 2) / 2)


def pen_series(p, window, L=128):
    """Position at L points of the window, centered and divided by the longer side of the bounding box"""
    t = p[:, 2] - p[0, 2] + np.arange(len(p)) * 1e-6
    g = np.linspace(0, window * 1000, L)
    xy = np.stack([np.interp(g, t, p[:, k]) for k in (0, 1)])
    center = (p[:, :2].max(0) + p[:, :2].min(0)) / 2
    return (xy - center[:, None]) / (np.ptp(p[:, :2], axis=0).max() + 1e-9)


def pen_split(G, X, seed, speed, per_shape=5):
    """Training series, training shapes and, for each test speed, the test series and shapes"""
    who, sp, y = (np.array([g[k] for g in G]) for k in range(3))
    rng = np.random.RandomState(100 + seed)
    train = np.isin(who, rng.permutation(np.unique(who))[:5])
    shapes = np.unique(y)
    tr = np.concatenate([rng.permutation(np.where((y == c) & (sp == speed) & train)[0])[:per_shape] for c in shapes])
    te = {s: np.concatenate([rng.permutation(np.where(~train & (sp == s) & (y == c))[0])[:20] for c in shapes]) for s in SPEEDS}
    return X[tr], y[tr], {s: (X[i], y[i]) for s, i in te.items()}


def duration_split(name, seed, train, limit=200, shortest=8):
    """Shorter and longer half of the recordings of every class. Recordings with fewer than `shortest` samples are not included"""
    (A, ya), (B, yb) = recordings(name)
    X, y = A + B, np.concatenate([ya, yb])
    d = np.array([x.shape[1] for x in X])
    ok = d >= shortest
    rng = np.random.RandomState(300 + seed)
    short, long = [], []
    for c in np.unique(y):
        i = np.where((y == c) & ok)[0]
        i = i[np.lexsort((rng.rand(len(i)), d[i]))]
        h = len(i) // 2
        short.append(i[:h])
        long.append(i[-h:] if h else i[:0])

    def sample(P):
        n = sum(len(p) for p in P)
        return np.concatenate([rng.permutation(p)[: max(1, int(round(limit * len(p) / n)))] if n > limit else p for p in P])

    short, long = sample(short), sample(long)
    tr, te = (short, long) if train == "short" else (long, short)
    window = int(np.quantile(d[ok], 0.95))
    g = np.linspace(0, window - 1, int(np.clip(window, 32, 200)))
    series = lambda I: np.stack([np.stack([np.interp(g, np.arange(d[i]), c) for c in X[i]]) for i in I])
    return series(tr), y[tr], series(te), y[te], d[tr], d[te]


def evaluate(path, make, A, ya, tests, **more):
    t = time.time()
    model = make().fit(A, ya)
    fit = time.time() - t
    classes = np.unique(np.concatenate([ya] + [y for _, y in tests.values()]))
    P = [np.searchsorted(classes, np.asarray(model.predict(X)).astype(str)) for X, _ in tests.values()]
    save(
        path,
        classes=classes,
        conds=list(tests),
        pred=np.concatenate(P).astype(np.int16),
        truth=np.concatenate([np.searchsorted(classes, y) for _, y in tests.values()]).astype(np.int16),
        sizes=[len(p) for p in P],
        weights=getattr(model, "weights_", ()),
        fit=fit,
        sec=time.time() - t,
        shape=A.shape,
        **more,
    )


if __name__ == "__main__":
    parts = sys.argv[1].split(",") if len(sys.argv) > 1 else ["pen", "durations"]
    if "pen" in parts:
        G = pen_gestures()
        _, window = pen_window(G)
        X = np.stack([pen_series(g[3], window) for g in G])
        for seed in range(5):
            for speed in SPEEDS:
                A, ya, tests = pen_split(G, X, seed, speed)
                for method, make in methods(seed).items():
                    path = os.path.join(PREDICTIONS, "pen", f"{method}__{speed}__{seed}")
                    if not exists(path):
                        evaluate(path, make, A, ya, tests, window=window)
    if "durations" in parts:
        for name in DURATIONS:
            for train in ("short", "long"):
                A, ya, B, yb, da, db = duration_split(name, 0, train)
                for method, make in methods(0).items():
                    path = os.path.join(PREDICTIONS, "durations", f"{method}__{name}__{train}__0")
                    if not exists(path):
                        evaluate(path, make, A, ya, {"other": (B, yb)}, dtr=da, dte=db)
