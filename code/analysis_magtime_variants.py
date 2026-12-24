"""MagTime and its variants on the 48 data sets (Table 1, Figures 3, 4 and 6, Supplementary Tables 16, 17 and 19).

The features of each clock are computed once, and all variants use the same features.
usage: python analysis_magtime_variants.py [splits] [noise]    noise: s.d. of the added noise in units of the s.d. of a channel"""

import os
import sys
import numpy as np
from clock import scale
from common import MAIN, PREDICTIONS, conditions, exists, save
from data import SETS, SUBSET, load
from magtime import TRANSFORMS, WEIGHTS, ClockFeatures, augment, select_weights

HALF_WIDTH = {"ordinary": None, "arc": 0.0, "fine": 0.05, "coarse": 0.4}
ALL = ("ordinary", "fine", "coarse")
VARIANTS = {  # clocks, feature transforms, candidate weights, speed augmentation
    "MagTime": (ALL, TRANSFORMS, WEIGHTS, True),
    "Ordinary clock only": (("ordinary",), TRANSFORMS, WEIGHTS, True),
    "Two magnetic clocks only": (("fine", "coarse"), TRANSFORMS, WEIGHTS, True),
    "Without the coarse clock": (("ordinary", "fine"), TRANSFORMS, WEIGHTS, True),
    "Without the fine clock": (("ordinary", "coarse"), TRANSFORMS, WEIGHTS, True),
    "Path length variant": (("ordinary", "arc"), TRANSFORMS, WEIGHTS, True),
    "Equal clock weights": (ALL, TRANSFORMS, (1.0,), True),
    "Without speed augmentation": (ALL, TRANSFORMS, WEIGHTS, False),
    "Convolutions only": (ALL, ("conv",), WEIGHTS, True),
    "Shapelets only": (ALL, ("shape",), WEIGHTS, True),
    "Convolutions, ordinary clock only": (("ordinary",), ("conv",), WEIGHTS, True),
    "Shapelets, ordinary clock only": (("ordinary",), ("shape",), WEIGHTS, True),
    "Ordinary clock, no augmentation": (("ordinary",), TRANSFORMS, WEIGHTS, False),
    "Fine clock only, no augmentation": (("fine",), TRANSFORMS, WEIGHTS, False),
}
ALL_KINDS = {"MagTime", "Ordinary clock only", "Two magnetic clocks only", "Ordinary clock, no augmentation"}


def add_noise(X, sd, level, rng):
    return X + level * sd[None, :, None] * rng.randn(*X.shape)


if __name__ == "__main__":
    splits = [int(s) for s in (sys.argv[1] if len(sys.argv) > 1 else "0,1,2").split(",")]
    noise = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
    folder = f"magtime_noise{noise:g}" if noise else "magtime"
    for split in splits:
        for name in SUBSET if noise else SETS:
            path = os.path.join(PREDICTIONS, folder, f"{name}__{split}")
            if exists(path):
                continue
            A, ya, B, yb = load(name, split)
            C = conditions(B, split, split == 0 and noise == 0 and name in SUBSET)
            if noise:
                rng, sd = np.random.RandomState(50 + split), scale(A)
                A = add_noise(A, sd, noise, rng)
                C = {c: add_noise(X, sd, noise, rng) for c, X in C.items()}
            copies, Y, folds, classes = augment(A, ya, split)
            sd = scale(A)
            train, test = {}, {}  # kernels of every clock and feature transform
            for clock, h in HALF_WIDTH.items():
                if clock == "arc" and split > 0:
                    continue
                features = ClockFeatures(h, split, 0.05)
                F = features.fit(copies, ya, sd)
                for k in TRANSFORMS:
                    train[clock, k] = F[k] @ F[k].T
                for c, X in C.items():
                    if clock != "arc" or c in MAIN:
                        Z = features(X)
                        for k in TRANSFORMS:
                            test[clock, k, c] = Z[k] @ F[k].T
            truth = np.searchsorted(classes, yb)
            out = dict(
                truth=truth.astype(np.int16), classes=classes, conds=list(C), sizes=[len(X) for X in C.values()], shape=A.shape
            )
            for variant, (clocks, transforms, weights, augmented) in VARIANTS.items():
                if any((clock, "conv") not in train for clock in clocks):
                    continue
                m = len(Y) if augmented else len(A)
                kernels = [sum(train[clock, k][:m, :m] for k in transforms) / len(transforms) for clock in clocks]
                w, penalty, dual, mean, candidates = select_weights(kernels, Y[:m], folds[:m], weights)
                used = [c for c in C if c in MAIN or variant in ALL_KINDS]
                pred = []
                for c in used:
                    K = [sum(test[clock, k, c][:, :m] for k in transforms) / len(transforms) for clock in clocks]
                    pred.append((sum(v * v * (k @ dual) for v, k in zip(w, K)) + mean).argmax(1))
                key = variant.replace(" ", "_")
                out |= {
                    "pred_" + key: np.concatenate(pred).astype(np.int16),
                    "conds_" + key: used,
                    "weights_" + key: w,
                    "ridge_penalty_" + key: penalty,
                }
                if variant == "MagTime":
                    out |= {"validation_error": [c[0] for c in candidates], "validation_weights": [c[1] for c in candidates]}
            save(path, **out)
