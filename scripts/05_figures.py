"""Make the three paper figures from the saved results."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import argparse, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data"); ap.add_argument("--res", default="results")
ap.add_argument("--out", default="paper/figures"); ap.add_argument("--train-end", type=int, default=202112)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
SEQ = ["#b9d6f6", "#7fb3ee", "#3f8ee4", "#1a5aa8"]
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "figure.dpi": 200, "savefig.bbox": "tight", "font.family": "DejaVu Sans"})

def qlabel(q): return f"{q // 100}Q{(q % 100) // 3}"
def style(ax):
    ax.set_axisbelow(True)

# Figure 1: common factor, estimated vs true
cf = pd.read_csv(f"{a.res}/common_factor.csv", index_col=0).iloc[:, 0]
tr = pd.Series(json.load(open(f"{a.data}/ground_truth.json"))["common_factor"]); tr.index = tr.index.astype(int)
tr = tr.loc[cf.index]; x = np.arange(len(cf))
fig, ax = plt.subplots(figsize=(6.2, 2.8)); style(ax)
ax.plot(x, tr.values, color=MUTED, lw=1.6, marker="o", ms=3.5, label="True factor")
ax.plot(x, cf.values, color=BLUE, lw=1.6, marker="o", ms=3.5, label="Estimated (posterior mean)")
ax.axhline(0, color=MUTED, lw=0.8)
ax.set_xticks(x[::8]); ax.set_xticklabels([qlabel(q) for q in cf.index[::8]])
ax.set_ylabel("Common stress factor"); ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
ax.set_title(f"Correlation between estimated and true factor: {np.corrcoef(cf.values, tr.values)[0, 1]:.2f}",
             fontsize=9, color=MUTED, loc="left")
fig.savefig(f"{a.out}/fig1_common_factor.png"); plt.close(fig)

# Figure 2: pooled quarterly downgrade rate, observed vs models
d = pd.read_csv(f"{a.res}/quarterly_downgrade_rates.csv")
qs = sorted(d["quarter"].unique()); x = np.arange(len(qs)); split = qs.index(a.train_end) + 0.5
fig, ax = plt.subplots(figsize=(6.2, 3.0)); style(ax)
obs = d[d["model"].str.startswith("B0")].set_index("quarter").loc[qs, "observed"] * 100
ax.axvspan(split, len(qs) - 0.5, color="#f3f3f3", zorder=0)
ax.plot(x, obs.values, color=INK, lw=1.8, marker="o", ms=3.5, label="Observed")
for key, col, lab in (("B0", AQUA, "B0 pooled matrix"), ("B1", ORANGE, "B1 two-stage"), ("B4", BLUE, "B4 joint (proposed)")):
    s = d[d["model"].str.startswith(key)].set_index("quarter").loc[qs, "expected"] * 100
    ax.plot(x, s.values, color=col, lw=1.4, label=lab)
ax.text(split + 0.3, 23.0, "test window", color=MUTED, va="top", fontsize=8)
ax.set_xticks(x[::8]); ax.set_xticklabels([qlabel(q) for q in qs[::8]])
ax.set_ylabel("Downgrade rate (% of obligor-questions)"); ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=8)
fig.savefig(f"{a.out}/fig2_downgrade_fit.png"); plt.close(fig)

# Figure 3: scenario paths
p = pd.read_csv(f"{a.res}/scenario_horizon_downgrade.csv").rename(columns={"scenario_name": "scen", "scenario": "quarter"})
g = p.assign(scenario=p["scen"], expected_downgrade_rate=p["expected_downgrade_rate"] * 100)
order = ["Baseline", "Adverse (about 1-in-5)", "Severe (about 1-in-10)", "Extreme (about 1-in-20)"]; qq = list(dict.fromkeys(p["quarter"]))
fig, ax = plt.subplots(figsize=(6.2, 3.0)); style(ax)
for name, col in zip(order, SEQ):
    s = g[g["scenario"] == name].set_index("quarter").loc[qq, "expected_downgrade_rate"]
    ax.plot(range(len(qq)), s.values, color=col, lw=2.0, marker="o", ms=4)
    ax.text(len(qq) - 0.9, s.values[-1], name.split(" (")[0], color=INK, va="center", fontsize=8)
ax.set_xticks(range(len(qq))); ax.set_xticklabels(qq); ax.set_xlim(-0.2, len(qq) + 0.9)
ax.set_ylabel("Expected downgrade rate (%)"); ax.set_xlabel("Scenario quarter")
fig.savefig(f"{a.out}/fig3_scenarios.png"); plt.close(fig)
print("figures written")

# Figure 4: counterparty grade distribution by scenario
gd = pd.read_csv(f"{a.res}/grade_distribution_Q+4.csv", index_col=0)
fig, ax = plt.subplots(figsize=(6.2, 3.0)); style(ax)
cols = {"Today": MUTED, "Baseline": SEQ[0], "Adverse (about 1-in-5)": SEQ[1],
        "Severe (about 1-in-10)": SEQ[2], "Extreme (about 1-in-20)": SEQ[3]}
for name, col in cols.items():
    ax.plot(gd.index, gd[name], color=col, lw=2.0, marker="o", ms=4, ls="--" if name == "Today" else "-",
            label=name.split(" (")[0])
ax.set_xticks(gd.index); ax.set_xticklabels([f"CG{g}" for g in gd.index])
ax.set_ylabel("Share of counterparties (%)"); ax.set_xlabel("Counterparty grade (CG1 best, CG10 worst)")
ax.legend(frameon=False, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.25), fontsize=8)
fig.savefig(f"{a.out}/fig4_grades.png"); plt.close(fig)
