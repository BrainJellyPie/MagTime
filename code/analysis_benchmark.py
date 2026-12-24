"""Baseline methods on 48 data sets (Table 1, Figures 3 and 4).

usage: python analysis_benchmark.py [splits, for example 0,1,2]"""

import os
import sys
import time
import numpy as np
import baselines
from common import MAIN, PREDICTIONS, conditions, exists, save
from data import SETS, SUBSET, load

# methods in the comparison under pauses, bursts, periodic changes, ramps and stronger smooth changes
ALL_KINDS = {"MultiRocket-Hydra", "MultiRocket-Hydra+", "KG-MTP+", "RDST+", "QUANT+", "1NN-DTW", "FRUITS"}

if __name__ == "__main__":
    for split in [int(s) for s in (sys.argv[1] if len(sys.argv) > 1 else "0,1,2").split(",")]:
        for name in SETS:
            A, ya, B, yb = load(name, split)
            C = conditions(B, split, split == 0 and name in SUBSET)
            classes = np.unique(np.concatenate([ya, yb]))
            for method, make in baselines.methods(split).items():
                path = os.path.join(PREDICTIONS, "benchmark", f"{method}__{name}__{split}")
                if exists(path):
                    continue
                t = time.time()
                model = make().fit(A, ya)
                fit = time.time() - t
                P = {
                    c: np.searchsorted(classes, np.asarray(model.predict(X)).astype(str))
                    for c, X in C.items()
                    if c in MAIN or method in ALL_KINDS
                }
                save(
                    path,
                    truth=np.searchsorted(classes, yb).astype(np.int16),
                    classes=classes,
                    conds=list(P),
                    pred=np.concatenate(list(P.values())).astype(np.int16),
                    sizes=[len(p) for p in P.values()],
                    fit=fit,
                    sec=time.time() - t,
                    shape=A.shape,
                )
