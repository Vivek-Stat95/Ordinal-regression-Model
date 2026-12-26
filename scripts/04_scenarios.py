"""Stress scenarios from the saved model: probabilities, allocated responses, summaries."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import argparse
import numpy as np, pandas as pd
from qordinal import (load_model, predict_responses, default_risk_score, allocate_responses,
                      scenario_summary)
from qordinal.allocate_responses import allocation_summary
from qordinal.model_store import required_mevs
from qordinal.signs import expected_sign

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data")
ap.add_argument("--model", default="results/model.json")
ap.add_argument("--out", default="results")
ap.add_argument("--horizon", type=int, default=4, help="quarter used for allocation tables")
a = ap.parse_args()

jf = load_model(a.model)
long = pd.read_csv(f"{a.data}/sample_long.csv")
last = long["max_yyyyqq"].max()
current = (long[long["max_yyyyqq"] == last][["obligor_id", "question", "max_response"]]
           .rename(columns={"max_response": "current_rating"}))
mevs = required_mevs(jf)
mu = {m: b["mu"][m] for b in jf["blocks"] for m in b["mevs"] for b in [b]}
sd = {m: b["sd"][m] for b in jf["blocks"] for m in b["mevs"] for b in [b]}

# name: (MEV shock in standard deviations in the stress direction, common-factor overlay)
SCEN = {"Baseline": (0.0, None), "Adverse (about 1-in-5)": (1.0, 0.84),
        "Severe (about 1-in-10)": (2.0, 1.28), "Extreme (about 1-in-20)": (3.0, 1.64)}
H = 6
ramp = np.minimum(1.0, np.arange(1, H + 1) / 3.0)          # reaches the full shock in quarter 3
idx = [f"Q+{h}" for h in range(1, H + 1)]

paths, allocs = [], []
risk = default_risk_score(current)
for name, (k, cstar) in SCEN.items():
    tab = pd.DataFrame({m: mu[m] + ramp * k * expected_sign(m) * sd[m] for m in mevs}, index=idx)
    s = scenario_summary(jf, tab, current, c_shock=cstar).assign(scenario=name)
    paths.append(s)
    pred = predict_responses(jf, tab, current, c_shock=cstar)
    al = allocate_responses(pred, risk)
    al["scenario_name"] = name
    allocs.append(al)
paths = pd.concat(paths); al = pd.concat(allocs)
paths.to_csv(f"{a.out}/scenario_paths.csv", index=False)
# horizon view: each quarter applied separately to today's portfolio (no roll-forward)
(al.groupby(["scenario_name", "scenario"])["p_downgrade"].mean().rename("expected_downgrade_rate")
   .reset_index().to_csv(f"{a.out}/scenario_horizon_downgrade.csv", index=False))

h = f"Q+{a.horizon}"
sub = al[al["scenario"] == h]
# monotonicity: allocated response never improves as severity rises
order = list(SCEN)
piv = sub.pivot_table(index=["obligor_id", "question"], columns="scenario_name",
                      values="allocated_response")[order]
assert (piv.diff(axis=1).iloc[:, 1:] >= 0).all().all(), "allocation is not monotone in severity"

sub[["obligor_id","question","current_rating","scenario_name","allocated_response"]].to_csv(f"{a.out}/scenario_allocations_{h}.csv", index=False)
port = (sub.groupby("scenario_name").agg(n=("allocated_response", "size"),
                                         expected_down=("p_downgrade", "mean"),
                                         allocated_down=("allocated_change", lambda x: (x > 0).mean()),
                                         allocated_up=("allocated_change", lambda x: (x < 0).mean()),
                                         mean_response_change=("allocated_change", "mean"))
        .loc[order].reset_index())
port.to_csv(f"{a.out}/scenario_portfolio_{h}.csv", index=False)
byq = (sub.groupby(["question", "scenario_name"]).agg(expected_down=("p_downgrade", "mean"),
                                                      allocated_down=("allocated_change", lambda x: (x > 0).mean()))
       .reset_index())
byq.to_csv(f"{a.out}/scenario_by_question_{h}.csv", index=False)
print(port.round(3).to_string())
print(byq.pivot(index="question", columns="scenario_name", values="allocated_down")[order].round(3))
print("monotone in severity: OK")
