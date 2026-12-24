"""Accuracy of LITE+ on the pen gestures (Table 2, Supplementary Table 10). Writes pen_lite.csv and pen_lite_magnetic_clocks.csv."""

import os
import numpy as np
import pandas as pd
from analysis_pen_and_durations import pen_gestures, pen_split
from common import RESULTS
from tables_main import files

if __name__ == "__main__":
    G = pen_gestures()
    who, index = np.array([g[0] for g in G]), np.arange(len(G))
    for channels, method, name in (
        ("original", "LITE+", "pen_lite"),
        ("magnetic_clocks", "LITE+ (magnetic clocks)", "pen_lite_magnetic_clocks"),
    ):
        R = []
        for (c, trained, seed, _), z in files("lite"):
            if c != channels:
                continue
            _, _, tests = pen_split(G, index, int(seed), trained)
            for tested in z["conds"].astype(str):
                correct = z["p_" + tested].argmax(1) == z["y_" + tested]
                w = who[tests[tested][0]]
                R += [
                    (method, trained, tested, int(seed), p, int(correct[w == p].sum()), int((w == p).sum())) for p in np.unique(w)
                ]
        D = pd.DataFrame(R, columns=["method", "trained", "tested", "seed", "participant", "right", "n"])
        D.to_csv(os.path.join(RESULTS, name + ".csv"), index=False)
