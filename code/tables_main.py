"""Accuracies and statistical comparisons from the stored predictions of the methods.

Writes benchmark.csv, speed_changes.csv, noise.csv, clock_weights.csv, pen.csv, durations.csv, other_classifiers.csv
and summary_tables.txt to the folder with the results."""

import glob
import os
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from common import MAIN, PREDICTIONS, RESULTS
from data import OTHER, SUBSET

VARIANTS = [
    "Ordinary clock only", "Two magnetic clocks only", "Without the coarse clock", "Without the fine clock", "Path length variant",
    "Equal clock weights", "Without speed augmentation", "Convolutions only", "Shapelets only", "Ordinary clock, no augmentation",
    "Fine clock only, no augmentation", "Convolutions, ordinary clock only", "Shapelets, ordinary clock only",
]  # fmt: skip
# methods in the comparison under all kinds of speed change
ALL_KINDS = [
    "MagTime", "Ordinary clock only", "Two magnetic clocks only", "Ordinary clock, no augmentation", "MultiRocket-Hydra",
    "MultiRocket-Hydra+", "KG-MTP+", "RDST+", "QUANT+", "1NN-DTW", "FRUITS",
]  # fmt: skip


def files(folder):
    """File names, split at the double underscores, and contents"""
    for f in glob.glob(os.path.join(PREDICTIONS, folder, "*.npz")):
        yield os.path.basename(f)[:-4].split("__"), np.load(f)


def magtime_accuracy(z, limit=None):
    """(variant, condition, accuracy) for a file with the predictions of MagTime and its variants"""
    size = dict(zip(z["conds"].astype(str), z["sizes"]))
    for key in z.files:
        if key.startswith("pred_"):
            start = 0
            for c in z["conds_" + key[5:]].astype(str):
                n = min(size[c], limit or size[c])
                yield key[5:].replace("_", " "), c, np.mean(z[key][start : start + n] == z["truth"][:n])
                start += size[c]


def accuracy(z, limit=None):
    """(condition, accuracy) for a file with the predictions of another method"""
    start = np.r_[0, np.cumsum(z["sizes"])]
    for i, c in enumerate(z["conds"].astype(str)):
        n = min(z["sizes"][i], limit or z["sizes"][i])
        yield c, np.mean(z["pred"][start[i] : start[i] + n] == z["truth"][:n])


def benchmark():
    R = []
    for (method, name, split), z in files("benchmark"):
        R += [(method, name, int(split), c, a, float(z["sec"])) for c, a in accuracy(z)]
    for (name, split), z in files("magtime"):
        R += [(method, name, int(split), c, a, np.nan) for method, c, a in magtime_accuracy(z)]
    return pd.DataFrame(R, columns=["method", "data", "seed", "cond", "acc", "sec"])


def speed_changes(limit=100):
    """Published split of 24 data sets with the same test series under every change of speed"""
    R = []
    for (method, name, split), z in files("benchmark"):
        if split == "0" and name in SUBSET and method in ALL_KINDS:
            R += [(method, name, c, a) for c, a in accuracy(z, limit)]
    for (name, split), z in files("magtime"):
        if split == "0" and name in SUBSET:
            R += [(method, name, c, a) for method, c, a in magtime_accuracy(z, limit) if method in ALL_KINDS]
    return pd.DataFrame(R, columns=["method", "data", "cond", "acc"])


def noise():
    R = []
    for level in (0.2, 0.5):
        for (name, split), z in files(f"magtime_noise{level:g}"):
            R += [(level, method, name, int(split), c, a) for method, c, a in magtime_accuracy(z)]
    return pd.DataFrame(R, columns=["level", "method", "data", "seed", "cond", "acc"])


def clock_weights():
    R = [(name, int(split), *z["weights_MagTime"], *z["shape"]) for (name, split), z in files("magtime")]
    return pd.DataFrame(R, columns=["data", "seed", "clock", "fine", "coarse", "n", "channels", "length"])


def pen():
    R = []
    for (method, trained, seed), z in files("pen"):
        k = np.r_[0, np.cumsum(z["sizes"])]
        for i, tested in enumerate(z["conds"].astype(str)):
            R.append((method, trained, tested, int(seed), np.mean(z["pred"][k[i] : k[i + 1]] == z["truth"][k[i] : k[i + 1]])))
    return pd.DataFrame(R, columns=["method", "trained", "tested", "seed", "acc"])


def durations():
    R = []
    for (method, name, trained, seed), z in files("durations"):
        R.append((method, name, trained, int(seed), np.mean(z["pred"] == z["truth"]), np.median(z["dtr"]), np.median(z["dte"])))
    return pd.DataFrame(R, columns=["method", "data", "trained", "seed", "acc", "dur_train", "dur_test"])


def other_classifiers(B):
    """Classifiers with speed augmentation on the original channels and with the magnetic clocks"""
    R = []
    for (method, name, split), z in files("other_classifiers"):
        magnetic = method.endswith(" (magnetic clocks)")
        for c, a in accuracy(z):
            R.append((method.replace(" (magnetic clocks)", ""), "magnetic" if magnetic else "ordinary", name, int(split), c, a))
    D = pd.DataFrame(R, columns=["method", "channels", "data", "seed", "cond", "acc"])
    original = B[B.method.str.endswith("+") & B.cond.isin(MAIN) & (B.seed == 0)].copy()
    original["method"], original["channels"] = original.method.str[:-1], "ordinary"
    D = pd.concat([D, original[D.columns]])
    return D[D.method.isin(D[D.channels == "magnetic"].method.unique())]


def signed_rank(d):
    """P value of the two-sided Wilcoxon signed-rank test. Differences of zero are omitted, differences of equal size
    share their mean rank, and the null distribution is enumerated over all signs of the ranks."""
    d = np.round(np.asarray(d, float), 9)
    d = d[d != 0]
    if len(d) == 0:
        return np.nan
    ranks = np.rint(2 * rankdata(np.abs(d))).astype(int)  # twice the ranks are whole numbers
    count = np.zeros(ranks.sum() + 1)
    count[0] = 1
    for r in ranks:
        count[r:] = count[r:] + count[: len(count) - r]
    w = min(ranks[d > 0].sum(), ranks[d < 0].sum())
    return min(1.0, 2 * count[: w + 1].sum() / count.sum())


def compare(P, reference="MagTime"):
    """P: accuracy with the data sets (or participants) as rows and the methods as columns.
    Mean, mean rank, wins, ties and losses of the reference, and two-sided Wilcoxon signed-rank tests with Holm adjustment"""
    P = P.dropna(axis=1)
    rank = P.rank(axis=1, ascending=False).mean()
    R = []
    for m in P.columns:
        d = (P[reference] - P[m]).round(9)  # equal differences share their rank
        different = d[d != 0]
        p = signed_rank(d) if m != reference else np.nan
        R.append(
            dict(
                method=m,
                mean=P[m].mean(),
                rank=rank[m],
                win=int((d > 0).sum()),
                tie=int(len(d) - len(different)),
                loss=int((d < 0).sum()),
                p=p,
            )
        )
    T = pd.DataFrame(R).set_index("method")
    p = T.p.dropna().sort_values()
    T["holm"] = pd.Series(np.maximum.accumulate(np.minimum(p.values * np.arange(len(p), 0, -1), 1)), index=p.index)
    return T.sort_values("mean", ascending=False)


if __name__ == "__main__":
    text = []

    def write(name, D):
        D.to_csv(os.path.join(RESULTS, name + ".csv"), index=False)
        return D

    def add(title, T):
        text.append(title + "\n" + T.round(4).to_string() + "\n")

    B = write("benchmark", benchmark())
    M = B[B.cond.isin(MAIN)].groupby(["method", "data", "cond"]).acc.mean().unstack()
    mean = M.mean(axis=1).unstack(0)
    methods = [m for m in mean if m not in VARIANTS]
    add(
        "Accuracy by speed condition, 48 data sets",
        M.groupby("method").mean().loc[methods, MAIN].sort_values("strong", ascending=False),
    )
    add("Mean over three speed conditions, 48 data sets", compare(mean[methods]))
    for c in MAIN:
        add(f"Speed condition: {c}", compare(M[c].unstack(0)[methods]))
    add("Data sets that were not used in the development", compare(mean.loc[[d for d in mean.index if d in OTHER], methods]))
    add("Variants of MagTime", compare(mean[["MagTime"] + [v for v in VARIANTS if v != "Path length variant"]]))
    S = B[(B.seed == 0) & B.cond.isin(MAIN) & B.method.isin(["MagTime", "Path length variant"])]
    add("Path length variant, published split", compare(S.groupby(["method", "data"]).acc.mean().unstack(0)))
    W = write("speed_changes", speed_changes())
    add("Accuracy by change of speed, 24 data sets", W.groupby(["cond", "method"]).acc.mean().unstack())
    kinds = W[W.cond.str.startswith(("pause", "burst", "periodic", "ramp"))]
    add("Mean over pauses, bursts, periodic changes and ramps", compare(kinds.groupby(["method", "data"]).acc.mean().unstack(0)))
    N = write("noise", noise())
    for level, g in N.groupby("level"):
        add(
            f"Added noise of {level:g} s.d., accuracy by speed condition",
            g.groupby(["method", "cond"]).acc.mean().unstack()[MAIN],
        )
    T = write("clock_weights", clock_weights())
    add("Weights of the clocks", T.groupby("data")[["clock", "fine", "coarse"]].mean().describe())
    P = write("pen", pen())
    add("Pen gestures, training speed and test speed", P.groupby(["method", "trained", "tested"]).acc.mean().unstack([1, 2]))
    D = write("durations", durations())
    add("Recordings of different durations", compare(D.groupby(["data", "method"]).acc.mean().unstack()))
    C = write("other_classifiers", other_classifiers(B))
    add("Other classifiers", C.groupby(["method", "channels", "cond"]).acc.mean().unstack([1, 2]))
    with open(os.path.join(RESULTS, "summary_tables.txt"), "w") as f:
        f.write("\n".join(text))
