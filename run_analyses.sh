# All analyses and tables. MAGTIME_DATA, FRUITS_DIR and MAGTIME_RESULTS are described in README.md
set -e
export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export PYTHONPATH="$(cd "$(dirname "$0")" && pwd)/code"
cd "$PYTHONPATH"
python analysis_simulations.py
python analysis_benchmark.py
python analysis_magtime_variants.py
python analysis_magtime_variants.py 0 0.2
python analysis_magtime_variants.py 0 0.5
python analysis_other_classifiers.py
python analysis_pen_and_durations.py
python analysis_stroke_recognizers.py
python analysis_dtw_duration_noise.py dtw_pen,length_pen,noise_pen,dtw_benchmark,three_clocks,dtw_durations,length_durations
python analysis_lite.py
python analysis_walking.py
python analysis_walking_autocorrelation.py
python analysis_walking_reference_sd.py
python tables_main.py
python tables_pen_participants.py
python tables_lite.py
python tables_dtw_duration_noise.py
