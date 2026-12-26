"""Generate the synthetic 10-year sample data set (40 quarters, 8 questions)."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import argparse, json, os
from qordinal.simulate import simulate_panel

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=2026)
ap.add_argument("--obligors", type=int, default=200)
ap.add_argument("--out", default="data")
a = ap.parse_args()

d = simulate_panel(seed=a.seed, n_obligors=a.obligors)
os.makedirs(a.out, exist_ok=True)
d["long"].to_csv(f"{a.out}/sample_long.csv", index=False)
d["mevs"].reset_index().to_csv(f"{a.out}/sample_mevs.csv", index=False)
t = d["truth"]
truth = {"seed": a.seed,
         "questions": {q: {"K": s["K"], "mevs": dict(s["mevs"]), "a_common": s["a"], "b_idio": s["b"]}
                       for q, s in t["spec"].items()},
         "common_factor": {str(k): float(v) for k, v in t["common_factor"].items()}}
json.dump(truth, open(f"{a.out}/ground_truth.json", "w"), indent=2)
print("rows:", len(d["long"]), " quarters:", d["long"]["max_yyyyqq"].nunique(),
      " MEV columns:", d["mevs"].shape[1])
