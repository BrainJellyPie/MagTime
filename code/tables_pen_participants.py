"""Accuracy on the pen gestures for each test participant (Figure 5(b), Supplementary Table 11). Writes pen_participants.csv."""

import os
import numpy as np
import pandas as pd
from analysis_pen_and_durations import pen_gestures, pen_split
from common import RESULTS
from tables_main import compare, files

if __name__ == "__main__":
    G = pen_gestures()
    who, index = np.array([g[0] for g in G]), np.arange(len(G))
    R = []
    for (method, trained, seed), z in files("pen"):
        k = np.r_[0, np.cumsum(z["sizes"])]
        _, _, tests = pen_split(G, index, int(seed), trained)
        for i, tested in enumerate(z["conds"].astype(str)):
            correct = z["pred"][k[i] : k[i + 1]] == z["truth"][k[i] : k[i + 1]]
            w = who[tests[tested][0]]
            R += [(method, trained, tested, int(seed), p, int(correct[w == p].sum()), int((w == p).sum())) for p in np.unique(w)]
    D = pd.DataFrame(R, columns=["method", "trained", "tested", "seed", "participant", "right", "n"])
    D.to_csv(os.path.join(RESULTS, "pen_participants.csv"), index=False)
    g = D[D.trained != D.tested].groupby(["participant", "method"])[["right", "n"]].sum()
    print(compare((g.right / g.n).unstack()).round(4).to_string())
