"""Baseline methods. The implementations are from the aeon library and, for FRUITS, from the authors' repository."""

import importlib
import os
import sys
import numpy as np
from clock import warp


class Augmented:
    """A classifier trained on the original training series and two copies with random changes of speed (suffix +)"""

    def __init__(self, make, seed):
        self.make, self.seed = make, seed

    def fit(self, X, y):
        rng = np.random.RandomState(self.seed + 1)
        copies = [X] + [warp(X, rng, s) for s in (0.5, 1.0)]
        self.model = self.make().fit(np.concatenate(copies), np.tile(y, 3))
        return self

    def predict(self, X):
        return self.model.predict(X)


class FRUITS:
    """Iterated sums that stay the same when samples are repeated, one set per channel, with a ridge classifier.
    FRUITS_DIR is the folder with the code of the original study."""

    def fit(self, X, y):
        from sklearn.linear_model import RidgeClassifierCV
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        np.NINF = -np.inf  # name in NumPy 1, for which the code was written
        folder = os.environ["FRUITS_DIR"]
        for p in (folder, os.path.join(folder, "experiments")):
            if p not in sys.path:
                sys.path.insert(0, p)
        self.sums, F = [], []
        for j in range(X.shape[1]):
            f = importlib.reload(importlib.import_module("fruit_twi")).fruit
            f.fit(X[:, j : j + 1])
            self.sums.append(f)
            F.append(f.transform(X[:, j : j + 1]))
        self.model = make_pipeline(StandardScaler(), RidgeClassifierCV(np.logspace(-3, 3, 10))).fit(self._finite(F), y)
        return self

    def _finite(self, F):
        return np.nan_to_num(np.hstack(F), posinf=0, neginf=0)

    def predict(self, X):
        return self.model.predict(self._finite([f.transform(X[:, j : j + 1]) for j, f in enumerate(self.sums)]))


class KGMTP:
    """KG-MTP with the number of features of Supplementary Note 2"""

    def __init__(self, seed):
        self.seed = seed

    def fit(self, X, y):
        from aeon.classification.convolution_based import KGMTPClassifier
        from magtime import features_per_channel

        self.model = KGMTPClassifier(n_kernels=features_per_channel(X.shape[1]), random_state=self.seed).fit(X, y)
        return self

    def predict(self, X):
        return self.model.predict(X)


class PathSignature:
    """Signature of the path with base point and lead-lag channels. The depth is the largest up to 6 with at most 4,000 terms"""

    def __init__(self, seed):
        self.seed = seed

    def fit(self, X, y):
        from aeon.classification.feature_based import SignatureClassifier

        c = 2 * X.shape[1]
        depth = max(k for k in range(2, 7) if k == 2 or sum(c**j for j in range(k + 1)) <= 4000)
        self.sd = X.std((0, 2), keepdims=True) + 1e-8
        self.model = SignatureClassifier(
            augmentation_list=("basepoint", "leadlag"), window_name="global", depth=depth, random_state=self.seed
        ).fit(X / self.sd, y)
        return self

    def predict(self, X):
        return self.model.predict(X / self.sd)


def methods(seed):
    """Names of the 17 baseline methods and functions that create them"""
    from aeon.classification.convolution_based import HydraClassifier, MiniRocketClassifier, MultiRocketHydraClassifier
    from aeon.classification.distance_based import KNeighborsTimeSeriesClassifier
    from aeon.classification.feature_based import Catch22Classifier
    from aeon.classification.interval_based import QUANTClassifier
    from aeon.classification.shapelet_based import RDSTClassifier

    M = {
        "MultiRocket-Hydra": lambda: MultiRocketHydraClassifier(random_state=seed),
        "KG-MTP": lambda: KGMTP(seed),
        "MiniRocket": lambda: MiniRocketClassifier(random_state=seed),
        "Hydra": lambda: HydraClassifier(random_state=seed),
        "QUANT": lambda: QUANTClassifier(random_state=seed),
        "RDST": lambda: RDSTClassifier(random_state=seed),
    }
    M |= {name + "+": (lambda make=make: Augmented(make, seed)) for name, make in M.items()}
    return M | {
        "1NN-DTW": lambda: KNeighborsTimeSeriesClassifier(distance="dtw", distance_params={"window": 0.2}),
        "1NN-ADTW": lambda: KNeighborsTimeSeriesClassifier(distance="adtw"),
        "Catch22": lambda: Catch22Classifier(random_state=seed),
        "Path signature": lambda: PathSignature(seed),
        "FRUITS": lambda: FRUITS(),
    }
