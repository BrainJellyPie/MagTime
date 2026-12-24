"""Public data sets. Files are downloaded once to the folder MAGTIME_DATA (../data if the variable is not set)."""

import os
import time
import urllib.error
import urllib.request
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("MAGTIME_DATA", os.path.join(HERE, "..", "data"))

# 10 development data sets outside the comparison
FURTHER = [
    "GunPoint", "Lightning7", "OSULeaf", "RacketSports", "ShakeGestureWiimoteZ", "ArticularyWordRecognition", "Handwriting",
    "Trace", "CBF", "ECG200",
]  # fmt: skip
# the 48 data sets of the comparison: 17 development data sets and 31 other data sets
DEVELOPMENT = [
    "AllGestureWiimoteX", "BasicMotions", "CharacterTrajectories", "Cricket", "ERing", "Epilepsy", "GestureMidAirD1",
    "GesturePebbleZ1", "JapaneseVowels", "Libras", "NATOPS", "PickupGestureWiimoteZ", "Plane", "Symbols", "SyntheticControl",
    "TwoLeadECG", "UWaveGestureLibrary",
]  # fmt: skip
OTHER = [
    "AllGestureWiimoteY", "AllGestureWiimoteZ", "GestureMidAirD2", "GestureMidAirD3", "GesturePebbleZ2", "CricketX", "CricketY",
    "CricketZ", "ToeSegmentation1", "ToeSegmentation2", "GunPointAgeSpan", "GunPointMaleVersusFemale", "GunPointOldVersusYoung",
    "ECG5000", "ECGFiveDays", "EOGHorizontalSignal", "EOGVerticalSignal", "InsectEPGRegularTrain", "SpokenArabicDigits",
    "TwoPatterns", "BME", "UMD", "SonyAIBORobotSurface1", "SonyAIBORobotSurface2", "Lightning2", "Haptics", "InlineSkate",
    "Mallat", "AsphaltRegularityCoordinates", "AsphaltPavementTypeCoordinates", "AsphaltObstaclesCoordinates",
]  # fmt: skip
SETS = DEVELOPMENT + OTHER
# 24 data sets for the additional kinds of speed change and added noise
SUBSET = SETS[0::2]
DOMAIN = {
    "Gesture": [
        "AllGestureWiimoteX", "AllGestureWiimoteY", "AllGestureWiimoteZ", "GestureMidAirD1", "GestureMidAirD2", "GestureMidAirD3",
        "GesturePebbleZ1", "GesturePebbleZ2", "PickupGestureWiimoteZ", "ERing", "NATOPS", "Libras", "UWaveGestureLibrary",
        "Symbols", "CharacterTrajectories",
    ],
    "Body motion": [
        "BasicMotions", "Cricket", "CricketX", "CricketY", "CricketZ", "Epilepsy", "ToeSegmentation1", "ToeSegmentation2",
        "GunPointAgeSpan", "GunPointMaleVersusFemale", "GunPointOldVersusYoung", "Haptics", "InlineSkate",
    ],
    "Biosignal": [
        "ECG5000", "ECGFiveDays", "TwoLeadECG", "EOGHorizontalSignal", "EOGVerticalSignal", "InsectEPGRegularTrain",
    ],
    "Sensor": [
        "JapaneseVowels", "SpokenArabicDigits", "Plane", "SonyAIBORobotSurface1", "SonyAIBORobotSurface2", "Lightning2",
        "AsphaltRegularityCoordinates", "AsphaltPavementTypeCoordinates", "AsphaltObstaclesCoordinates",
    ],
    "Simulated": ["SyntheticControl", "TwoPatterns", "BME", "UMD", "Mallat"],
}  # fmt: skip
GROUP = {name: domain for domain, names in DOMAIN.items() for name in names}
# 16 data sets with recordings of different durations
DURATIONS = [
    "AllGestureWiimoteX", "AllGestureWiimoteY", "AllGestureWiimoteZ", "GestureMidAirD1", "GestureMidAirD2", "GestureMidAirD3",
    "GesturePebbleZ1", "GesturePebbleZ2", "PickupGestureWiimoteZ", "ShakeGestureWiimoteZ", "CharacterTrajectories",
    "JapaneseVowels", "SpokenArabicDigits", "AsphaltRegularityCoordinates", "AsphaltPavementTypeCoordinates",
    "AsphaltObstaclesCoordinates",
]  # fmt: skip


def download(url, name, timeout=300):
    path = os.path.join(DATA, name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not os.path.exists(path):
        for wait in (5, 15, 45, 90, 0):
            try:
                content = urllib.request.urlopen(url, timeout=timeout).read()
                break
            except urllib.error.HTTPError as e:
                if e.code not in (429, 500, 502, 503, 504) or not wait:
                    raise
                time.sleep(wait)
        with open(path, "wb") as f:
            f.write(content)
    return path


def recordings(name):
    """Published training and test part, each with a list of arrays (channels, samples) of the original duration and the classes"""
    cache = os.path.join(DATA, "cache", name + ".npz")
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=False)
        parts = []
        for part in ("TRAIN", "TEST"):
            v, start, k = z[part + "_v"], z[part + "_o"], int(z["k"])
            X = [v[start[i] : start[i + 1]].reshape(k, -1).astype(float) for i in range(len(start) - 1)]
            parts.append((X, z[part + "_y"]))
        return parts
    from aeon.datasets import load_from_ts_file
    from aeon.datasets.tsc_datasets import tsc_zenodo

    parts = []
    for part in ("TRAIN", "TEST"):
        url = f"https://zenodo.org/records/{tsc_zenodo[name]}/files/{name}_{part}.ts"
        X, y = load_from_ts_file(download(url, f"ucr/{name}/{name}_{part}.ts"))
        parts.append(([complete(np.asarray(x, float)) for x in X], np.asarray(y).astype(str)))
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    d = dict(k=parts[0][0][0].shape[0])
    for part, (X, y) in zip(("TRAIN", "TEST"), parts):
        d[part + "_v"] = np.concatenate([x.ravel() for x in X]).astype(np.float32)
        d[part + "_o"] = np.r_[0, np.cumsum([x.size for x in X])]
        d[part + "_y"] = y
    np.savez_compressed(cache, **d)
    return parts


def complete(x):
    """Linear interpolation of missing values. The recording ends at the last measured value"""
    ok = np.isfinite(x)
    n = max(int(o.nonzero()[0].max()) + 1 if o.any() else 2 for o in ok)
    t = np.arange(n)
    return np.stack([np.interp(t, t[o[:n]], c[:n][o[:n]]) if o[:n].sum() > 1 else np.zeros(n) for c, o in zip(x, ok)])


def resample(x, L):
    g, t = np.linspace(0, x.shape[1] - 1, L), np.arange(x.shape[1])
    return np.stack([np.interp(g, t, c) for c in x])


def load(name, split=0, limit=200):
    """Training and test series of a split with the same number of samples.

    Split 0 is the published split with a random sample of `limit` series from larger parts. The other splits
    are random divisions of all series with the class proportions of the published training part."""
    (A, ya), (B, yb) = recordings(name)
    if split == 0:
        rng = np.random.RandomState(0)
        a = rng.permutation(len(A))[:limit] if len(A) > limit else np.arange(len(A))
        b = rng.permutation(len(B))[:limit] if len(B) > limit else np.arange(len(B))
        A, ya, B, yb = [A[i] for i in a], ya[a], [B[i] for i in b], yb[b]
    else:
        X, y = A + B, np.concatenate([ya, yb])
        rng = np.random.RandomState(1000 + split)
        n, m = min(len(A), limit), min(len(B), limit)
        tr = []
        for c in np.unique(ya):
            i = rng.permutation(np.where(y == c)[0])
            k = max(1, int(round(n * np.mean(ya == c))))
            tr.append(i[: min(k, max(1, len(i) - 1))])
        tr = np.concatenate(tr)
        te = rng.permutation(np.setdiff1d(np.arange(len(y)), tr))[:m]
        A, ya, B, yb = [X[i] for i in tr], y[tr], [X[i] for i in te], y[te]
    L = int(np.clip(int(np.median([x.shape[1] for x in A])), 32, 200))
    return np.stack([resample(x, L) for x in A]), ya, np.stack([resample(x, L) for x in B]), yb
