# qordinal

Ordinal transition models for qualitative obligor responses with macroeconomic drivers,
a common stress factor and scenario-sensitive response allocation.

This repository accompanies the paper *Macro-Driven Ordinal Transition Models for Obligor
Stress Testing* (`paper/QRD_paper.pdf`). **All data here are simulated.** The motivating
portfolio is confidential and is not included.

## What the code does

1. **Selects 1–2 macro variables (MEVs) per question** from hundreds of candidates, with
   economic sign rules, a same-series rule and a diversity rule across questions.
2. **Fits a joint model** across questions. Each question has row-specific thresholds,
   its own MEVs, a loading on a common stress factor and an idiosyncratic term. The
   unexplained parts are integrated out by Gauss–Hermite quadrature.
3. **Projects scenarios** of any severity by fixing the common factor at a quantile
   (0.84, 1.28, 1.64, 2.33 for 1-in-5, 1-in-10, 1-in-20, 1-in-100). No AR(1) dynamics.
4. **Allocates a scenario-sensitive response to each obligor**, monotone in severity.
5. **Saves and loads** the fitted model as one JSON file.
6. **Maps responses to a counterparty grade** with a weighted scorecard (`qordinal/scorecard.py`): weighted sum of 1–4 scores, non-financial PD, master-scale grade. Weights, calibration and master scale are illustrative defaults. Replace them with your own.

## Install

```bash
git clone <your-repository-url> && cd qordinal
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
pytest -q            # 10 tests, a few seconds
```

## Quick start

```bash
python3 scripts/01_generate_data.py     # or use the files already in data/
python3 scripts/02_fit_model.py         # select MEVs, fit, save results/model.json
python3 scripts/04_scenarios.py         # scenarios and allocated responses
python3 scripts/06_credit_grades.py     # weighted score, PD and grade by scenario
```

```python
from qordinal import load_model, predict_responses, default_risk_score, allocate_responses
from qordinal.model_store import required_mevs
import pandas as pd

jf = load_model("results/model.json")
print(required_mevs(jf))                         # columns the scenario table needs
# scen: rows = scenario quarters, columns = required MEVs (levels, same transformation)
# current: columns obligor_id, question, current_rating
pred  = predict_responses(jf, scen, current, c_shock=1.28)   # 1-in-10 overlay
alloc = allocate_responses(pred, default_risk_score(current))
```

Use your own data in the same long format: `obligor_id, question, year, max_yyyyqq,
max_response, lagged_response` plus a quarter-level MEV table. The highest response must be
the worst. Questions may have different numbers of categories.

## Layout

| Path | Content |
|:--|:--|
| `qordinal/ordinal_mev_model.py` | single-question model, quadrature likelihood, MEV selection |
| `qordinal/multi_question_model.py` | per-question selection, diversity assignment, repair loop, joint fit, scenarios |
| `qordinal/allocate_responses.py` | rank-based allocation of responses to obligors |
| `qordinal/model_store.py` | save, load and predict from a JSON model |
| `qordinal/scorecard.py` | weighted score, non-financial PD, optional financial-PD blend, grade |
| `qordinal/signs.py` | keyword table of expected MEV signs (edit for your portfolio) |
| `qordinal/benchmarks.py` | benchmark models B0–B3 and held-out evaluation |
| `qordinal/simulate.py` | data generator with known truth, plus `simulate_panel_flex` for the experiments |
| `qordinal/experiments.py` | lean B0/B1/B2/B4 comparison used by the robustness experiments |
| `scripts/` | numbered scripts that reproduce every table and figure |
| `data/` | 10-year sample (40 quarters, 8 questions) and `ground_truth.json` |
| `data/experiments/` | one simulated data set (seed 11) for each experiment setting |
| `results/` | outputs of the scripts, including `monte_carlo/` |
| `paper/` | paper source, figures and PDF (`paper/build.sh`) |

## Reproduce the paper

```bash
scripts/run_all.sh                     # about 15 minutes on two cores
scripts/run_monte_carlo.sh "101 102 103 104 105 106" /tmp/mc
paper/build.sh                         # needs pandoc and xelatex
```

## Robustness experiments

`scripts/07_experiments.py` runs four experiments (3 seeds per setting, resumable, about an hour):
migration frequency (5–20%), other data-generating processes (persistent factor, tail-amplified
MEV effects, two independent factor groups), obligor count and history length, and common
loadings and noise (including heavy-tailed shocks). Outputs: `results/experiments/raw_runs.csv`
and `summary_by_level.csv`. `scripts/08_experiment_figures.py` draws the paper figure.

## Notes

* The expected-sign table in `qordinal/signs.py` is a modelling choice. Policy rates are
  set to +1 (a rise signals stress). Change it if rates fall in your stress episodes.
* Thirty quadrature nodes suffice for the sample. Refit with 60 nodes as a check on
  portfolios with many obligors per quarter.
* Results on simulated data do not carry over to real portfolios without testing.

## Licence and citation

Add a licence file of your choice before publishing. Cite the paper and the references in
`references.md`.
