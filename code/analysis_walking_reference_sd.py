"""Number of strides from the fine clock with the s.d. of the reference recording (Supplementary Table 15)."""

import os
import numpy as np
import pandas as pd
from analysis_walking import CLOCKS, CONDITIONS, LEVELS, add_noise, strides, walking_recordings
from clock import advance
from common import RESULTS

if __name__ == "__main__":
    R = walking_recordings()
    rows = []
    for who in sorted({k[0] for k in R}):
        for level in LEVELS:
            available = [c for c in CONDITIONS if (who, c) in R]
            Z = {c: add_noise(R[who, c][0], level, who, c) for c in available}

            def per_stride(c, sd):
                s = advance(Z[c][None], CLOCKS["fine"], sd, 0.0)[0]
                contacts = R[who, c][1]
                return (s[contacts[1:]] - s[contacts[:-1]])[strides(contacts)].mean()

            own = {c: per_stride(c, Z[c].std(1)) for c in Z}
            for a in CONDITIONS[:4]:
                if a in Z:
                    for b in Z:
                        if b != a:
                            reference = abs(per_stride(b, Z[a].std(1)) / own[a] - 1)
                            rows.append(
                                dict(
                                    participant=who,
                                    noise=level,
                                    ref=a,
                                    rec=b,
                                    recording_sd=abs(own[b] / own[a] - 1),
                                    reference_sd=reference,
                                )
                            )
    pd.DataFrame(rows).to_csv(os.path.join(RESULTS, "walking_reference_sd.csv"), index=False)
