"""Folders, changes of speed for the test series and files with predictions."""

import os
import numpy as np
from clock import warp, warp_kind

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.environ.get("MAGTIME_RESULTS", os.path.join(HERE, "..", "results"))
PREDICTIONS = os.path.join(RESULTS, "predictions")

# original speed, mild change and strong change (s.d. of the log speed of 0.5 and 1)
MAIN = ["original", "mild", "strong"]
STRENGTHS = [0.25, 0.75, 1.25, 1.5, 2.0]
# pauses: length of a series with pauses that do not overlap, divided by its length without pauses
# bursts, periodic changes and ramps: ratio of the highest to the lowest speed
KINDS = {"pause": [4 / 3, 2.0, 4.0], "burst": [2.0, 4.0, 8.0], "periodic": [2.0, 4.0, 8.0], "ramp": [2.0, 4.0, 8.0]}


def conditions(X, split, all_kinds=False, limit=100):
    """Test series X at the original speed and with changed speeds.

    The random changes depend on the split only and are the same for all methods. With `all_kinds`,
    the first `limit` series are also returned with five further strengths of the smooth change
    and with pauses, bursts, periodic changes and ramps."""
    rng = lambda k: np.random.RandomState(7919 * (split + 1) + k)
    C = {"original": X, "mild": warp(X, rng(7), 0.5), "strong": warp(X, rng(8), 1.0)}
    if all_kinds:
        S = X[:limit]
        for i, s in enumerate(STRENGTHS):
            C[f"smooth {s:g}"] = warp(S, rng(20 + i), s)
        for i, (kind, levels) in enumerate(KINDS.items()):
            for j, r in enumerate(levels):
                C[f"{kind} {r:.2g}"] = warp_kind(S, rng(40 + 10 * i + j), kind, r)
    return C


def exists(path):
    """True if the predictions of a method are already available"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return os.path.exists(path + ".npz")


def save(path, **arrays):
    np.savez_compressed(path + ".npz", **arrays)
