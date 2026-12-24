"""Number of strides from the clocks (Figure 5(d),(e), Supplementary Tables 14 and 15).

21 participants with an accelerometer on the thigh walked on a treadmill at 2, 3, 4 and 5 km/h and outdoors ("fl").
Instrumented insoles give the foot contacts. One treadmill recording of a participant gives the advance of a clock per
stride, and the number of strides in another recording is the advance of the clock divided by this value."""

import io
import os
import zipfile
import numpy as np
import pandas as pd
from clock import advance
from common import RESULTS
from data import DATA, download

CONDITIONS = ["2", "3", "4", "5", "fl"]
LEVELS = (0.0, 0.1, 0.2, 0.5)
CLOCKS = {"arc": 0.0, "fine": 0.05, "coarse": 0.4}
URL = "https://zenodo.org/records/17629131/files/zenodo.zip?download=1"


def walking_recordings():
    """(participant, condition): acceleration (three axes, samples) and samples of the foot contacts"""
    cache = os.path.join(DATA, "cache", "walk.npz")
    if not os.path.exists(cache):
        archive, out = zipfile.ZipFile(download(URL, "thigh/zenodo.zip")), {}
        for f in archive.namelist():
            if f.endswith(".csv"):
                d = pd.read_csv(io.BytesIO(archive.read(f)), usecols=["x", "y", "z", "IC"])
                p = os.path.basename(f)[:-4].split("_")
                out[f"{p[0]}_{p[-1]}_x"] = d[["x", "y", "z"]].values.T.astype(np.float32)
                out[f"{p[0]}_{p[-1]}_ic"] = np.where(d.IC.values > 0)[0]
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        np.savez_compressed(cache, **out)
    z = np.load(cache)
    keys = sorted({k.rsplit("_", 1)[0] for k in z.files})
    return {tuple(k.split("_")): (z[k + "_x"].astype(float), z[k + "_ic"]) for k in keys}


def strides(contacts):
    """Intervals between successive contacts of 0.6 to 3 s. Longer intervals contain missing contacts"""
    d = np.diff(contacts)
    return (d > 60) & (d < 300)


def add_noise(X, level, participant, condition):
    rng = np.random.RandomState(int(participant[1:]) * 10 + CONDITIONS.index(condition))
    return X + level * X.std(1, keepdims=True) * rng.randn(*X.shape)


if __name__ == "__main__":
    rows = []
    for (who, c), (X, contacts) in walking_recordings().items():
        ok = strides(contacts)
        for level in LEVELS:
            Z = add_noise(X, level, who, c)
            S = {"time": np.arange(X.shape[1]) / 100.0} | {k: advance(Z[None], h, Z.std(1), 0.0)[0] for k, h in CLOCKS.items()}
            for clock, s in S.items():
                d = (s[contacts[1:]] - s[contacts[:-1]])[ok]
                rows.append(
                    dict(
                        participant=who,
                        cond=c,
                        noise=level,
                        clock=clock,
                        strides=int(ok.sum()),
                        per_stride=d.mean(),
                        cv=d.std() / d.mean(),
                    )
                )
    D = pd.DataFrame(rows)
    D.to_csv(os.path.join(RESULTS, "walking_per_stride.csv"), index=False)
    rows = []
    for (who, level, clock), g in D.groupby(["participant", "noise", "clock"]):
        g = g.set_index("cond")
        for a in CONDITIONS[:4]:
            for b in CONDITIONS:
                if a != b and a in g.index and b in g.index:
                    n = g.strides[b]
                    count = g.per_stride[b] * n / g.per_stride[a]
                    rows.append(
                        dict(
                            participant=who,
                            noise=level,
                            clock=clock,
                            trained=a,
                            counted=b,
                            strides=n,
                            count=count,
                            error=abs(count / n - 1),
                        )
                    )
    pd.DataFrame(rows).to_csv(os.path.join(RESULTS, "walking_count.csv"), index=False)
