"""Select MEVs per question, assign diverse combinations, fit the joint model, save it."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import argparse, json, os
import numpy as np, pandas as pd
from qordinal import save_model, common_factor_posterior
from qordinal.pipeline import load_panel, mev_columns, fit_pipeline

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data")
ap.add_argument("--out", default="results")
ap.add_argument("--top-screen", type=int, default=20)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

df, mevs = load_panel(f"{a.data}/sample_long.csv", f"{a.data}/sample_mevs.csv")
r = fit_pipeline(df, mev_columns(mevs), top_screen=a.top_screen)
jf, asg = r["jf"], r["assignment"]

save_model(jf, f"{a.out}/model.json", notes="synthetic sample, full 40 quarters", assignment=asg)
asg.reset_index().assign(mevs=lambda d: d["mevs"].apply(" | ".join)).to_csv(
    f"{a.out}/mev_assignment.csv", index=False)
jf["summary"].reset_index().assign(mevs=lambda d: d["mevs"].apply(" | ".join)).to_csv(
    f"{a.out}/joint_summary.csv", index=False)
r["repair_log"].to_csv(f"{a.out}/repair_log.csv", index=False)
common_factor_posterior(jf).to_csv(f"{a.out}/common_factor.csv")
for q, s in r["sel"].items():
    s["ranking"].head(20).assign(mevs=lambda d: d["mevs"].apply(" | ".join)).to_csv(
        f"{a.out}/ranking_{q}.csv", index=False)

# recovery against ground truth (only available for simulated data)
gt_path = f"{a.data}/ground_truth.json"
if os.path.exists(gt_path):
    gt = json.load(open(gt_path))
    rows = []
    for b in jf["blocks"]:
        t = gt["questions"][b["q"]]
        est = dict(zip(b["mevs"], b["gamma"]))
        rows.append({"question": b["q"], "K": t["K"],
                     "true_mevs": " | ".join(f"{m} ({g:+.2f})" for m, g in t["mevs"].items()),
                     "est_mevs": " | ".join(f"{m} ({g:+.2f})" for m, g in est.items()),
                     "true_a": t["a_common"], "est_a": b["a"],
                     "true_b": t["b_idio"], "est_b": b["b"]})
    pd.DataFrame(rows).to_csv(f"{a.out}/recovery.csv", index=False)
    cf = common_factor_posterior(jf)
    tc = pd.Series(gt["common_factor"]); tc.index = tc.index.astype(int)
    print("corr(posterior c_t, true c_t) =", round(float(np.corrcoef(cf.values, tc.loc[cf.index].values)[0, 1]), 3))
print(jf["summary"].round(3))
