"""Seven classifiers with the readings of the two magnetic clocks as additional channels (Figure 6(c), Supplementary Table 18).

All classifiers have speed augmentation. usage: python analysis_other_classifiers.py [splits]"""

import os
import sys
import numpy as np
import baselines
from baselines import Augmented
from clock import magnetic_time, scale
from common import PREDICTIONS, conditions, exists, save
from data import SETS, load

CLASSIFIERS = ["MiniRocket", "Hydra", "QUANT", "RDST", "MultiRocket-Hydra", "Catch22", "1NN-DTW"]


class WithMagneticClocks:
    """A classifier with the original channels and the readings of the fine and the coarse clock"""

    def __init__(self, make, sd):
        self.make, self.sd = make, sd

    def add(self, X):
        return np.concatenate([X] + [magnetic_time(X, h, self.sd) for h in (0.05, 0.4)], axis=1)

    def fit(self, X, y):
        self.model = self.make().fit(self.add(X), y)
        return self

    def predict(self, X):
        return self.model.predict(self.add(X))


if __name__ == "__main__":
    for split in [int(s) for s in (sys.argv[1] if len(sys.argv) > 1 else "0").split(",")]:
        methods = baselines.methods(split)
        for name in SETS:
            A, ya, B, yb = load(name, split)
            C, sd = conditions(B, split), scale(A)
            classes = np.unique(np.concatenate([ya, yb]))
            for method in CLASSIFIERS:
                for magnetic in (False, True):
                    path = os.path.join(
                        PREDICTIONS, "other_classifiers", f"{method}{' (magnetic clocks)' if magnetic else ''}__{name}__{split}"
                    )
                    # analysis_benchmark.py gives the results of the classifiers with the suffix +
                    if exists(path) or (not magnetic and method + "+" in methods):
                        continue
                    make = (lambda: WithMagneticClocks(methods[method], sd)) if magnetic else methods[method]
                    model = Augmented(make, split).fit(A, ya)
                    P = [np.searchsorted(classes, np.asarray(model.predict(X)).astype(str)) for X in C.values()]
                    save(
                        path,
                        truth=np.searchsorted(classes, yb).astype(np.int16),
                        classes=classes,
                        conds=list(C),
                        pred=np.concatenate(P).astype(np.int16),
                        sizes=[len(p) for p in P],
                    )
