"""Number of strides from the main period of the acceleration (Supplementary Table 15).

The main period between 0.6 and 3 s of the autocorrelation, summed over the three axes, divides the duration of walking."""

import os
import numpy as np
import pandas as pd
from analysis_walking import LEVELS, add_noise, strides, walking_recordings
from common import RESULTS

if __name__ == "__main__":
    rows = []
    for (who, c), (X, contacts) in walking_recordings().items():
        d = np.diff(contacts)[strides(contacts)]
        for level in LEVELS:
            Z = add_noise(X, level, who, c)
            Z = (Z - Z.mean(1, keepdims=True)) / Z.std(1, keepdims=True)
            n = Z.shape[1]
            a = np.fft.irfft((np.abs(np.fft.rfft(Z, 2 * n, axis=1)) ** 2).sum(0))[:300] / (n - np.arange(300))
            count = d.sum() / (60 + int(np.argmax(a[60:300])))
            rows.append(dict(participant=who, cond=c, noise=level, strides=len(d), count=count, error=abs(count / len(d) - 1)))
    pd.DataFrame(rows).to_csv(os.path.join(RESULTS, "walking_autocorrelation.csv"), index=False)
