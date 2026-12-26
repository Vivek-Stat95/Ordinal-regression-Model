"""Figure and tables for the robustness experiments (reads results/experiments/raw_runs.csv)."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import argparse, re
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--res", default="results/experiments"); ap.add_argument("--out", default="paper/figures")
ap.add_argument("--seeds", type=int, nargs="+", default=[11, 12, 13])
a = ap.parse_args()
raw = pd.read_csv(f"{a.res}/raw_runs.csv")
raw = raw[(raw["error"].fillna("") == "") & raw["seed"].isin(a.seeds)].copy()
n_obl = raw["level"].map(lambda s: int(s.split()[0]) if s.endswith("obligors") else 200)
raw["n_test_obs"] = 96 * n_obl                               # 8 questions x 12 test quarters x obligors
for m in ("B1", "B2", "B4"):
    raw[f"{m}_gain_pt"] = 1000 * raw[f"{m}_gain"] / raw["n_test_obs"]     # log-lik gain per 1,000 records
raw["B4_minus_B1_pt"] = raw["B4_gain_pt"] - raw["B1_gain_pt"]
raw["found_share_B4"] = raw["B4_found"] / 13
raw.to_csv(f"{a.res}/raw_runs_normalised.csv", index=False)

cols = ["migration", "B1_gain_pt", "B4_gain_pt", "B4_minus_B1_pt", "B1_rmse", "B4_rmse",
        "B1_found", "B4_found", "B4_spur", "c_corr", "a_mean"]
g = raw.groupby(["experiment", "level"], sort=False)[cols].agg(["mean", "std"])
g.columns = [f"{c}_{s}" for c, s in g.columns]
g["runs"] = raw.groupby(["experiment", "level"], sort=False).size()
g.reset_index().to_csv(f"{a.res}/summary_normalised.csv", index=False)

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE = "#257de0", "#f47230"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "figure.dpi": 200,
                     "savefig.bbox": "tight", "font.family": "DejaVu Sans"})
ref = g.loc[("0 Reference", "reference")]

def panel(ax, exp, label_fn, xlab, order=None, with_ref=True, xval=None):
    sub = g.loc[exp].copy()
    sub["x"] = [xval(l) for l in sub.index] if xval else range(len(sub))
    if with_ref:
        sub.loc["reference", :] = ref
        sub.loc["reference", "x"] = xval("reference") if xval else np.nan
    sub = sub.sort_values("x")
    for m, col, lab in (("B1", ORANGE, "B1 two-stage"), ("B4", BLUE, "B4 joint")):
        ax.errorbar(sub["x"], sub[f"{m}_gain_pt_mean"], yerr=sub[f"{m}_gain_pt_std"].fillna(0), color=col,
                    marker="o", ms=3.5, lw=1.5, capsize=2, label=lab)
    ax.set_xlabel(xlab); ax.set_ylabel("Test gain vs B0 per 1,000 records")
    return sub

fig, axs = plt.subplots(2, 3, figsize=(7.6, 5.4))
mig = lambda l: float(raw[(raw["level"] == l)]["migration"].mean()) * 100 if l != "reference" else float(raw[raw["level"] == "reference"]["migration"].mean()) * 100
panel(axs[0, 0], "1 Migration frequency", None, "Migration frequency (% of records)", xval=mig)
panel(axs[0, 1], "3a Obligors", None, "Obligors per question",
      xval=lambda l: 200 if l == "reference" else int(l.split()[0]))
axs[0, 1].set_xscale("log"); axs[0, 1].set_xticks([25, 100, 400]); axs[0, 1].set_xticklabels(["25", "100", "400"]); axs[0, 1].minorticks_off()
panel(axs[0, 2], "3b History", None, "Training quarters",
      xval=lambda l: 28 if l == "reference" else int(l.split()[0]))
panel(axs[1, 0], "4 Dependence and noise", None, "Common-loading multiplier",
      xval=lambda l: 1.0 if l == "reference" else (float(l.split("x")[1]) if l.startswith("common") else np.nan))
sub = g.loc["4 Dependence and noise"]; sub = sub[sub.index.str.startswith("idio")].copy()
sub.loc["reference"] = ref; sub["x"] = [1.0 if i == "reference" else float(i.split("x")[1]) for i in sub.index]; sub = sub.sort_values("x")
for m, col in (("B1", ORANGE), ("B4", BLUE)):
    axs[1, 1].errorbar(sub["x"], sub[f"{m}_gain_pt_mean"], yerr=sub[f"{m}_gain_pt_std"].fillna(0), color=col, marker="o", ms=3.5, lw=1.5, capsize=2)
axs[1, 1].set_xlabel("Idiosyncratic-sd multiplier"); axs[1, 1].set_ylabel("Test gain vs B0 per 1,000 records")
# panel f: B4 minus B1 test gain across all settings
lv = g.reset_index()
axs[1, 2].barh(range(len(lv)), lv["B4_minus_B1_pt_mean"], xerr=lv["B4_minus_B1_pt_std"].fillna(0), color=BLUE,
               height=0.7, error_kw={"lw": 0.8, "capsize": 1.5, "ecolor": MUTED})
axs[1, 2].set_yticks(range(len(lv))); axs[1, 2].set_yticklabels(lv["level"], fontsize=6.5)
axs[1, 2].invert_yaxis(); axs[1, 2].axvline(0, color=MUTED, lw=0.8)
axs[1, 2].set_xlabel("B4 minus B1 gain per 1,000 records")
for ax, t in zip(axs.flat, "abcdef"):
    ax.set_title(t, loc="left", fontsize=8, fontweight="bold", color=INK)
axs[0, 0].legend(frameon=False, fontsize=7)
fig.tight_layout()
os.makedirs(a.out, exist_ok=True)
fig.savefig(f"{a.out}/fig4_experiments.png"); print("figure written")
