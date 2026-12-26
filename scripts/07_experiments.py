"""Robustness experiments: migration frequency, other data-generating processes,
sample size and history length, factor dependence and noise. Resumable."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import argparse, io, json, contextlib
from multiprocessing import Pool
import numpy as np, pandas as pd
from qordinal.simulate import simulate_panel_flex
from qordinal.experiments import run_comparison, calibrate_migration

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="results/experiments")
ap.add_argument("--data-out", default="data/experiments")
ap.add_argument("--seeds", type=int, nargs="+", default=[11, 12, 13, 14])
ap.add_argument("--top-screen", type=int, default=7)
ap.add_argument("--procs", type=int, default=2)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True); os.makedirs(a.data_out, exist_ok=True)

cal_path = f"{a.out}/migration_calibration.json"
if os.path.exists(cal_path):
    cal = json.load(open(cal_path))
else:
    cal = {str(t): calibrate_migration(t / 100) for t in (5, 10, 20)}
    json.dump(cal, open(cal_path, "w"), indent=2)

# (experiment, level label, simulator keyword arguments)
GRID = [("0 Reference", "reference", {})]
GRID += [("1 Migration frequency", f"{t}% target", {"migration_scale": cal[str(t)]}) for t in (5, 10, 20)]
GRID += [("2 Other DGP", "persistent common factor (AR1, 0.7)", {"common": "ar1"}),
         ("2 Other DGP", "tail-amplified MEV effects", {"mev_effect": "tail"}),
         ("2 Other DGP", "two independent factor groups", {"dependence": "two_group"})]
GRID += [("3a Obligors", f"{n} obligors", {"n_obligors": n}) for n in (25, 100, 400)]
GRID += [("3b History", f"{n} training quarters", {"n_train": n}) for n in (16, 24, 52)]
GRID += [("4 Dependence and noise", f"common loadings x{s}", {"a_scale": s}) for s in (0.0, 2.0, 3.0)]
GRID += [("4 Dependence and noise", f"idiosyncratic sd x{s}", {"b_scale": s}) for s in (0.5, 2.0)]
GRID += [("4 Dependence and noise", "heavy-tailed shocks (t, 4 df)", {"shock": "t4"})]


def job(args):
    exp, level, kw, seed = args
    with contextlib.redirect_stdout(io.StringIO()):
        d = simulate_panel_flex(seed=seed, **kw)
        n_train = kw.get("n_train", 28)
        try:
            r = run_comparison(d["long"], d["mevs"], n_train, d["truth"], top_screen=a.top_screen)
            r["error"] = ""
        except Exception as e:                                   # keep the grid running
            r = {"error": repr(e)[:200]}
    if seed == a.seeds[0]:                                       # keep one data set per configuration
        tag = f"{exp.split()[0]}_{level}".replace(" ", "_").replace("%", "pct").replace("(", "").replace(")", "") \
                  .replace(",", "").replace("/", "-")
        d["long"].to_csv(f"{a.data_out}/{tag}_long.csv.gz", index=False)
        d["mevs"].reset_index().to_csv(f"{a.data_out}/{tag}_mevs.csv.gz", index=False)
    return {"experiment": exp, "level": level, "seed": seed, **r}


raw_path = f"{a.out}/raw_runs.csv"
done = pd.read_csv(raw_path) if os.path.exists(raw_path) else pd.DataFrame(columns=["experiment", "level", "seed"])
todo = [(e, l, kw, s) for e, l, kw in GRID for s in a.seeds
        if not ((done["experiment"] == e) & (done["level"] == l) & (done["seed"] == s)).any()]
print(f"{len(todo)} runs to do, {len(done)} already done", flush=True)
with Pool(a.procs) as pool:
    for i, row in enumerate(pool.imap_unordered(job, todo), 1):
        done = pd.concat([done, pd.DataFrame([row])], ignore_index=True)
        done.to_csv(raw_path, index=False)
        print(f"[{i}/{len(todo)}] {row['experiment']} | {row['level']} | seed {row['seed']} "
              f"{'ERROR ' + row['error'] if row.get('error') else ''}", flush=True)

# aggregate
ok = done[(done["error"].fillna("") == "") & done["seed"].isin(a.seeds)].copy()
ok["B4_minus_B1"] = ok["B4_gain"] - ok["B1_gain"]
cols = ["migration", "B1_gain", "B2_gain", "B4_gain", "B4_minus_B1", "B1_rmse", "B4_rmse",
        "B1_found", "B4_found", "B4_spur", "c_corr", "a_mean"]
g = ok.groupby(["experiment", "level"], sort=False)[cols].agg(["mean", "std"])
g.columns = [f"{c}_{s}" for c, s in g.columns]
g["runs"] = ok.groupby(["experiment", "level"], sort=False).size()
g.reset_index().to_csv(f"{a.out}/summary_by_level.csv", index=False)
print(g[[f"{c}_mean" for c in cols] + ["runs"]].round(2).to_string())
