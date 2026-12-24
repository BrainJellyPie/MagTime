"""LITE+ on the pen gestures with the original channels and with the readings of the magnetic clocks as additional channels
(Table 2, Supplementary Table 10). usage: python analysis_lite.py [original,magnetic_clocks]"""

import os
import sys
import numpy as np
import torch
from analysis_pen_and_durations import SPEEDS, pen_gestures, pen_series, pen_split, pen_window
from clock import magnetic_time, scale, warp
from common import PREDICTIONS, exists, save
from lite import LITEClassifier

EPOCHS = 500  # with three versions of every series, as many series as 1,500 epochs without speed augmentation

if __name__ == "__main__":
    torch.set_num_threads(1)
    G = pen_gestures()
    _, window = pen_window(G)
    X = np.stack([pen_series(g[3], window) for g in G])
    for channels in sys.argv[1].split(",") if len(sys.argv) > 1 else ("original", "magnetic_clocks"):
        for seed in range(5):
            for speed in SPEEDS:
                path = os.path.join(PREDICTIONS, "lite", f"{channels}__{speed}__{seed}__0")
                if exists(path):
                    continue
                A, ya, tests = pen_split(G, X, seed, speed)
                sd, rng = scale(A), np.random.RandomState(seed + 1)
                add = lambda Z: (
                    Z if channels == "original" else np.concatenate([Z] + [magnetic_time(Z, h, sd) for h in (0.05, 0.4)], axis=1)
                )
                copies = np.concatenate([A] + [warp(A, rng, s) for s in (0.5, 1.0)])
                model = LITEClassifier(1000 * seed, EPOCHS).fit(add(copies), np.tile(ya, 3))
                classes = np.unique(np.concatenate([ya] + [y for _, y in tests.values()]))
                out = {}
                for s, (B, yb) in tests.items():
                    P = np.zeros((len(B), len(classes)), np.float32)
                    P[:, np.searchsorted(classes, model.classes_)] = model.predict_proba(add(B))
                    out["p_" + s], out["y_" + s] = P, np.searchsorted(classes, yb).astype(np.int16)
                save(path, classes=classes, conds=list(tests), epochs=EPOCHS, loss=model.loss_, shape=A.shape, **out)
