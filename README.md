# MagTime

A classifier that recognizes time series across speeds. MagTime reads every series on the ordinary clock and on two magnetic clocks, which advance when the signal moves. This repository contains the code of the experiments.

## Contents

| File | Content |
|---|---|
| `code/clock.py`, `code/magtime.py` | Magnetic clocks and the classifier |
| `code/data.py` | Download and preparation of the public data sets |
| `code/baselines.py`, `code/lite.py` | Baseline methods |
| `code/analysis_*.py` | One script for each experiment |
| `code/tables_*.py` | Accuracies and statistical tests from the predictions |
| `run_analyses.sh` | All experiments in order |

## Installation

Python 3.13 with the packages in `requirements.txt`:

```
pip install -r requirements.txt
```

## Example

```python
import numpy as np
from clock import magnetic_time
from magtime import MagTimeClassifier

# X, X_new: arrays with the axes series, channels and samples     y: classes of the series in X
Z = magnetic_time(X, h=0.05)                       # readings of the fine clock
labels = MagTimeClassifier().fit(X, y).predict(X_new)
```

## Experiments

The scripts download the public data sets to the folder `data/`. They save the predictions in `results/predictions/` and continue from predictions that are already available there. `FRUITS_DIR` is the full path of the folder with the code of the FRUITS study. Other folders for the data and the results are set by the full paths in `MAGTIME_DATA` and `MAGTIME_RESULTS`.

```
export FRUITS_DIR=/path/to/fruits
bash run_analyses.sh
```

| Script | Experiment | Figures and tables of the paper |
|---|---|---|
| `analysis_simulations.py` | Remaining shift and noise | Figure 2, Supplementary Tables 20 to 22 |
| `analysis_benchmark.py` | 17 baseline methods on 48 data sets | Figures 3 and 4, Table 1, Supplementary Tables 4 to 7 and 9 |
| `analysis_magtime_variants.py` | MagTime and its variants, added noise | Figures 3, 4 and 6, Table 1, Supplementary Tables 4 to 9, 16, 17 and 19 |
| `analysis_other_classifiers.py` | Magnetic clocks in other classifiers | Figure 6, Supplementary Table 18 |
| `analysis_pen_and_durations.py` | Pen gestures and recordings of different durations | Figure 5, Table 2, Supplementary Tables 10 to 13 and 23 |
| `analysis_stroke_recognizers.py` | $1 recognizer, $P recognizer, Protractor and the path length variant | Figure 5, Table 2, Supplementary Tables 10 and 11 |
| `analysis_dtw_duration_noise.py` | Variants of DTW, normalized duration, three ordinary clocks, pen gestures with noise | Table 2, Supplementary Tables 8 and 10 to 12 |
| `analysis_lite.py` | LITE+ with and without the magnetic clocks | Table 2, Supplementary Table 10 |
| `analysis_walking.py`, `analysis_walking_autocorrelation.py`, `analysis_walking_reference_sd.py` | Number of strides | Figure 5, Supplementary Tables 14 and 15 |
| `tables_main.py`, `tables_pen_participants.py`, `tables_lite.py`, `tables_dtw_duration_noise.py` | Accuracies and statistical tests | All tables |

## Data

The time series data sets are available at https://www.timeseriesclassification.com and are downloaded by `data.py`. The pen gestures of Wobbrock, Wilson and Li (2007) are available at https://github.com/htfy96/dollar and belong in the folder `data/pen/logs`. The walking data of Lendt (2025) are available at https://doi.org/10.5281/zenodo.17629131 (CC BY 4.0) and are downloaded by `analysis_walking.py`.
