"""MagTime: features on the ordinary clock and on two magnetic clocks, one weight for each clock and a ridge classifier."""

import itertools
import numpy as np
from clock import magnetic_time, scale, warp

CLOCKS = (None, 0.05, 0.4)  # ordinary clock, half-widths of the fine and the coarse clock
TRANSFORMS = ("conv", "shape")  # convolution features and shapelet features
WEIGHTS = (1.0, 0.5, 0.2)
PENALTIES = np.logspace(-6, 1.5, 16)
STRENGTHS = (0.5, 1.0)  # s.d. of the log speed of the two copies


def features_per_channel(channels):
    return 50_000 if channels <= 6 else max(50_000 // channels, 1260)


class FeatureTransforms:
    """Convolution features (KG-MTP) and shapelet features (RDST) of the aeon library"""

    def __init__(self, seed, transforms=TRANSFORMS):
        self.seed, self.transforms = seed, transforms

    def fit(self, X, y):
        from aeon.transformations.collection.convolution_based._kgmtp import KGMTP
        from aeon.transformations.collection.shapelet_based import RandomDilatedShapeletTransform

        if "conv" in self.transforms:
            self.conv = KGMTP(n_kernels=features_per_channel(X.shape[1]), random_state=self.seed)
            self.conv.fit(X.astype(np.float32))
        if "shape" in self.transforms:
            self.shape = RandomDilatedShapeletTransform(random_state=self.seed).fit(X.astype(np.float64), y)
        return self

    def __call__(self, X):
        F = {}
        if "conv" in self.transforms:
            F["conv"] = np.asarray(self.conv.transform(X.astype(np.float32)), np.float32)
        if "shape" in self.transforms:
            F["shape"] = np.asarray(self.shape.transform(X.astype(np.float64)), np.float32)
        return {k: np.nan_to_num(v, posinf=0, neginf=0) for k, v in F.items()}


class Standardize:
    """Standardized features divided by the square root of their number"""

    def __init__(self, F):
        self.mean = F.mean(0)
        self.sd = F.std(0) + 1e-3 * np.abs(F).mean() + 1e-8
        self.factor = 1 / np.sqrt(F.shape[1])

    def __call__(self, F):
        F = F - self.mean
        F /= self.sd
        F *= self.factor
        return F


class ClockFeatures:
    """Features of the readings of one clock"""

    def __init__(self, h, seed, eps, transforms=TRANSFORMS):
        self.h, self.seed, self.eps, self.transforms = h, seed, eps, transforms

    def read(self, X):
        return X if self.h is None else magnetic_time(X, self.h, self.sd, self.eps)

    def fit(self, copies, y, sd):
        """copies: the original training series, followed by the copies with random changes of speed"""
        self.sd = sd
        self.extract = FeatureTransforms(self.seed, self.transforms).fit(self.read(copies[0]), y)
        F = [self.extract(self.read(X)) for X in copies]
        F = {k: np.vstack([f[k] for f in F]) for k in self.transforms}
        self.standardize = {k: Standardize(v) for k, v in F.items()}
        return {k: self.standardize[k](v) for k, v in F.items()}

    def __call__(self, X):
        F = self.extract(self.read(X))
        return {k: self.standardize[k](F[k]) for k in self.transforms}


def stratified_folds(y, rng, k=5):
    f = np.empty(len(y), int)
    for c in np.unique(y):
        i = np.where(y == c)[0]
        f[i] = (np.arange(len(i)) + rng.randint(k)) % k if len(i) < k else rng.permutation(len(i)) % k
    return f


def augment(X, y, seed, strengths=STRENGTHS):
    """Original series and copies, class indicators, folds with all copies of a series together, and classes"""
    rng = np.random.RandomState(seed + 1)
    copies = [X] + [warp(X, rng, s) for s in strengths]
    m, classes = len(copies), np.unique(y)
    Y = np.where(np.tile(y, m)[:, None] == classes[None], 1.0, -1.0)
    return copies, Y, np.tile(stratified_folds(y, rng), m), classes


def validation_error(K, Y, folds):
    """Mean squared error of ridge regression in cross-validation for every penalty"""
    E = np.zeros(len(PENALTIES))
    for k in np.unique(folds):
        tr, te = folds != k, folds == k
        mean = Y[tr].mean(0)
        L, U = np.linalg.eigh(K[np.ix_(tr, tr)])
        P = K[np.ix_(te, tr)] @ U
        Q = U.T @ (Y[tr] - mean)
        for j, a in enumerate(PENALTIES):
            E[j] += ((P @ (Q / (np.maximum(L, 0) + a)[:, None]) + mean - Y[te]) ** 2).sum()
    return E / len(K)


def select_weights(kernels, Y, folds, weights=WEIGHTS):
    """Weights of the clocks and ridge penalty with the lowest validation error, and the ridge solution"""
    kernels = [K.astype(np.float64) for K in kernels]
    candidates = []
    for w in itertools.product(weights if len(kernels) > 1 else (1.0,), repeat=len(kernels)):
        if max(w) == 1:
            e = validation_error(sum(v * v * K for v, K in zip(w, kernels)), Y, folds)
            candidates.append((e.min(), w, PENALTIES[e.argmin()]))
    _, w, penalty = min(candidates, key=lambda c: c[0])
    K = sum(v * v * k for v, k in zip(w, kernels))
    mean = Y.mean(0)
    dual = np.linalg.solve(K + penalty * np.eye(len(K)), Y - mean)
    return w, penalty, dual, mean, candidates


class MagTimeClassifier:
    """MagTime with the interface of scikit-learn. X: series, channels, samples; y: classes"""

    def __init__(self, clocks=CLOCKS, strengths=STRENGTHS, weights=WEIGHTS, eps=0.05, seed=0, transforms=TRANSFORMS, seeds=None):
        self.clocks, self.strengths, self.weights, self.eps = clocks, strengths, weights, eps
        self.seed, self.transforms, self.seeds = seed, transforms, seeds

    def fit(self, X, y):
        copies, Y, folds, self.classes_ = augment(X, y, self.seed, self.strengths)
        sd = scale(X)
        q = 1 / np.sqrt(len(self.transforms))
        self.clock_features_, F = [], []
        for i, h in enumerate(self.clocks):
            features = ClockFeatures(h, self.seed if self.seeds is None else self.seeds[i], self.eps, self.transforms)
            F.append({k: v * q for k, v in features.fit(copies, y, sd).items()})
            self.clock_features_.append(features)
        kernels = [sum(v @ v.T for v in f.values()) for f in F]
        self.weights_, self.penalty_, dual, self.mean_, self.candidates_ = select_weights(kernels, Y, folds, self.weights)
        self.coef_ = [{k: (w * w * q * (v.T @ dual)).astype(np.float32) for k, v in f.items()} for w, f in zip(self.weights_, F)]
        return self

    def decision_function(self, X):
        return sum(sum(v @ c[k] for k, v in f(X).items()) for f, c in zip(self.clock_features_, self.coef_)) + self.mean_

    def predict(self, X):
        return self.classes_[self.decision_function(X).argmax(1)]
