#!/usr/bin/env bash
# Reproduce the data, the fits, the benchmarks, the scenarios and the figures.
# Runtime: about 15 minutes on two CPU cores (steps 2 and 3 dominate).
set -e
cd "$(dirname "$0")/.."
python3 scripts/01_generate_data.py          # data/sample_long.csv, data/sample_mevs.csv
python3 scripts/02_fit_model.py              # results/model.json and selection tables
python3 scripts/03_benchmarks.py             # results/benchmark_summary.csv, allocation_check.csv
python3 scripts/04_scenarios.py              # results/scenario_*.csv
python3 scripts/06_credit_grades.py          # results/grade_*.csv
python3 scripts/05_figures.py                # paper/figures/*.png
python3 scripts/07_experiments.py --seeds 11 12 13 --procs 1   # about an hour
python3 scripts/08_experiment_figures.py
# optional: scripts/run_monte_carlo.sh "101 102 103 104 105 106" /tmp/mc
