"""Accuracies of the methods in analysis_dtw_duration_noise.py. Writes pen_variants.csv, benchmark_dtw.csv and durations_variants.csv."""

import os
import numpy as np
import pandas as pd
from analysis_pen_and_durations import pen_gestures, pen_split
from common import RESULTS
from tables_main import files

if __name__ == "__main__":
    G = pen_gestures()
    who, index = np.array([g[0] for g in G]), np.arange(len(G))
    pen, benchmark, durations = [], [], []
    for (part, method, a, b), z in files("dtw_duration_noise"):
        correct = {c: z["p_" + c] == z["y_" + c] for c in z["conds"].astype(str)}
        if part == "pen":
            _, _, tests = pen_split(G, index, int(b), a)
            for c, h in correct.items():
                w = who[tests[c][0]]
                pen += [
                    dict(
                        method=method,
                        trained=a,
                        tested=c,
                        seed=int(b),
                        participant=p,
                        right=int(h[w == p].sum()),
                        n=int((w == p).sum()),
                    )
                    for p in np.unique(w)
                ]
        if part == "benchmark":
            for c, h in correct.items():
                benchmark.append(
                    dict(
                        method=method,
                        data=a,
                        cond=c,
                        acc=h.mean(),
                        acc100=h[:100].mean(),
                        window=z["selected"][0],
                        penalty=z["selected"][1],
                    )
                )
        if part == "durations":
            durations.append(dict(method=method, data=a, trained=b, acc=correct["other"].mean()))
    for name, rows in (("pen_variants", pen), ("benchmark_dtw", benchmark), ("durations_variants", durations)):
        pd.DataFrame(rows).to_csv(os.path.join(RESULTS, name + ".csv"), index=False)
