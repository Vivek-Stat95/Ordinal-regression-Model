"""Carry allocated responses through the weighted scorecard to the counterparty grade (CG)."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import argparse
import numpy as np, pandas as pd
from qordinal.scorecard import grade_obligors, DEFAULT_MASTER_SCALE

ap = argparse.ArgumentParser()
ap.add_argument("--res", default="results"); ap.add_argument("--data", default="data")
ap.add_argument("--horizon", default="Q+4")
a = ap.parse_args()

# ILLUSTRATIVE weights (sum to one). Replace with the lender's own weights.
WEIGHTS = {"Q1": 0.20, "Q2": 0.15, "Q3": 0.15, "Q4": 0.10, "Q5": 0.10, "Q6": 0.10, "Q7": 0.10, "Q8": 0.10}
K = {"Q1": 4, "Q2": 4, "Q3": 4, "Q4": 4, "Q5": 4, "Q6": 3, "Q7": 3, "Q8": 3}

al = pd.read_csv(f"{a.res}/scenario_allocations_{a.horizon}.csv")
order = ["Baseline", "Adverse (about 1-in-5)", "Severe (about 1-in-10)", "Extreme (about 1-in-20)"]
today = al[al["scenario_name"] == "Baseline"].rename(columns={"current_rating": "response"})
g0 = grade_obligors(today, WEIGHTS, K)                    # grade today
rows, dist, mig = [], [], {}
for name in order:
    r = al[al["scenario_name"] == name].rename(columns={"allocated_response": "response"})
    g = grade_obligors(r, WEIGHTS, K)
    move = g["grade"] - g0["grade"]
    rows.append({"scenario": name, "mean_score": g["weighted_score"].mean(), "mean_pd_pct": 100 * g["pd_nonfin"].mean(),
                 "mean_grade": g["grade"].mean(), "share_downgraded_pct": 100 * (move > 0).mean(),
                 "share_down_2plus_pct": 100 * (move >= 2).mean(), "share_upgraded_pct": 100 * (move < 0).mean()})
    dist.append(pd.Series(g["grade"].value_counts(normalize=True)).reindex(range(1, 11), fill_value=0).mul(100)
                .rename(name))
    mig[name] = pd.crosstab(g0["grade"], g["grade"])
base = pd.Series(g0["grade"].value_counts(normalize=True)).reindex(range(1, 11), fill_value=0).mul(100).rename("Today")
out = pd.DataFrame(rows); out.insert(1, "today_mean_score", g0["weighted_score"].mean())
out.insert(2, "today_mean_pd_pct", 100 * g0["pd_nonfin"].mean())
out.to_csv(f"{a.res}/grade_scenarios_{a.horizon}.csv", index=False)
pd.concat([base] + dist, axis=1).rename_axis("grade").to_csv(f"{a.res}/grade_distribution_{a.horizon}.csv")
print(out.round(2).to_string()); print(pd.concat([base] + dist, axis=1).round(1))
# monotonicity of the grade in severity for every obligor
gr = pd.concat({n: grade_obligors(al[al["scenario_name"] == n].rename(columns={"allocated_response": "response"}),
                                  WEIGHTS, K)["grade"] for n in order}, axis=1)
assert (gr.diff(axis=1).iloc[:, 1:] >= 0).all().all(), "grade not monotone in severity"
print("grade monotone in severity: OK")
