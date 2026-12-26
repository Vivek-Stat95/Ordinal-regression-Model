"""Out-of-sample comparison of the proposed model with four benchmarks (B0-B4)."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import argparse, json
import numpy as np, pandas as pd
from scipy.stats import rankdata
from qordinal import (predict_responses, default_risk_score, allocate_responses, scenario_matrices)
from qordinal.pipeline import load_panel, mev_columns, fit_pipeline
from qordinal.ordinal_mev_model import base_name
from qordinal import benchmarks as B

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data")
ap.add_argument("--out", default="results")
ap.add_argument("--train-end", type=int, default=202112)
ap.add_argument("--top-screen", type=int, default=20)
a = ap.parse_args()

df, mevs = load_panel(f"{a.data}/sample_long.csv", f"{a.data}/sample_mevs.csv")
cands = mev_columns(mevs)
M = mevs.set_index("max_yyyyqq")
gt = json.load(open(f"{a.data}/ground_truth.json"))

# ---- fit everything on the training window only
r = fit_pipeline(df, cands, top_screen=a.top_screen, train_end=a.train_end)
sel, jf, sd = r["sel"], r["jf"], r["sign_dict"]
dtr = r["df"]
qs = sorted(sel)
trq = sel[qs[0]]["quarters"]
teq = np.sort(df.loc[df["max_yyyyqq"] > a.train_end, "max_yyyyqq"].unique())
Mtr, Mte = M.loc[trq], M.loc[teq]
Ntr = {q: sel[q]["N"] for q in qs}
Kq = {q: sel[q]["K"] for q in qs}
Nte = {q: B.counts_array(df, q, Kq[q], teq) for q in qs}
T = len(trq)

models, P_tr, P_te, chosen = {}, {}, {}, {}
def rec(name, q, ll_tr, ll_te, npar, P_train, P_test, mevs_used):
    models.setdefault(name, []).append({"question": q, "train_ll": ll_tr, "test_ll": ll_te, "n_par": npar})
    P_tr.setdefault(name, {})[q], P_te.setdefault(name, {})[q] = P_train, P_test
    chosen.setdefault(name, {})[q] = list(mevs_used)

for q in qs:
    K = Kq[q]
    # B0
    P0 = B.fit_b0(Ntr[q])
    rec("B0 pooled matrix", q, B.b0_quarter_loglik(P0, Ntr[q]).sum(), B.b0_quarter_loglik(P0, Nte[q]).sum(),
        K * (K - 1), np.tile(P0, (T, 1, 1)), np.tile(P0, (len(teq), 1, 1)), [])
    # B1
    f1 = B.fit_b1(Mtr, trq, Ntr[q], sd)
    mtr, mte = B.b1_mu(f1, Mtr), B.b1_mu(f1, Mte)
    rec("B1 two-stage OLS", q, B.re_quarter_loglik(f1["C"], f1["sigma"], mtr, Ntr[q]).sum(),
        B.re_quarter_loglik(f1["C"], f1["sigma"], mte, Nte[q]).sum(), K * (K - 1) + len(f1["gamma"]) + 2,
        B.re_matrices(f1["C"], f1["sigma"], mtr), B.re_matrices(f1["C"], f1["sigma"], mte), f1["mevs"])
    # B2 (row thresholds, per question) and B3 (shared thresholds)
    for name, spec in (("B2 per-question RE", "row"), ("B3 shared thresholds", "shared")):
        kw = dict(ranking=sel[q]["ranking"], null=sel[q]["null"]) if spec == "row" else {}
        f = B.fit_re_model(dtr, q, K, trq, Ntr[q], cands, sd, spec=spec, top_screen=a.top_screen, **kw)
        mtr, mte = B.re_mu(f, Mtr), B.re_mu(f, Mte)
        rec(name, q, f["loglik"], B.re_quarter_loglik(f["C"], f["sigma"], mte, Nte[q]).sum(),
            f["n_par"], B.re_matrices(f["C"], f["sigma"], mtr), B.re_matrices(f["C"], f["sigma"], mte), f["mevs"])

# B4 joint
jt_te, marg_te = B.joint_heldout(jf, Mte, Nte)
Pj_tr, Pj_te = scenario_matrices(jf, Mtr), scenario_matrices(jf, Mte)
for b in jf["blocks"]:
    q = b["q"]; K = b["C"].shape[0]
    models.setdefault("B4 joint (proposed)", []).append(
        {"question": q, "train_ll": np.nan, "test_ll": float(marg_te[q].sum()), "n_par": K * (K - 1) + len(b["mevs"]) + 2})
    P_tr.setdefault("B4 joint (proposed)", {})[q], P_te.setdefault("B4 joint (proposed)", {})[q] = Pj_tr[q], Pj_te[q]
    chosen.setdefault("B4 joint (proposed)", {})[q] = list(b["mevs"])

# ---- summary table
n_te = sum(N.sum() for N in Nte.values())
true_base = {q: {base_name(m) for m in gt["questions"][q]["mevs"]} for q in qs}
rows = []
for name, lst in models.items():
    d = pd.DataFrame(lst)
    joint = name.startswith("B4")
    train_ll = jf["loglik"] if joint else d["train_ll"].sum()
    test_ll = float(jt_te.sum()) if joint else d["test_ll"].sum()
    npar = int(d["n_par"].sum())
    eo_te = B.expected_vs_observed(P_te[name], Nte, teq)
    eo_tr = B.expected_vs_observed(P_tr[name], Ntr, trq)
    found = sum(len(true_base[q] & {base_name(m) for m in chosen[name][q]}) for q in qs)
    extra = sum(len({base_name(m) for m in chosen[name][q]} - true_base[q]) for q in qs)
    rows.append({"model": name, "n_par": npar, "train_ll": train_ll, "BIC_train": -2 * train_ll + npar * np.log(T),
                 "test_ll": test_ll, "test_ll_per_transition": test_ll / n_te,
                 "rmse_train_pp": B.annual_rmse(eo_tr), "rmse_test_pp": B.annual_rmse(eo_te),
                 "true_series_found": found, "spurious_series": extra})
summ = pd.DataFrame(rows)
summ["test_ll_gain_vs_B0"] = summ["test_ll"] - summ.loc[0, "test_ll"]
os.makedirs(a.out, exist_ok=True)
summ.to_csv(f"{a.out}/benchmark_summary.csv", index=False)
print(summ.round(3).to_string())
print("B4 test log-lik, sum of per-question marginals:", round(sum(m.sum() for m in marg_te.values()), 2),
      "| joint (common factor shared):", round(float(jt_te.sum()), 2))

pd.DataFrame([{"model": m, "question": q, "mevs": " | ".join(v)} for m, d in chosen.items() for q, v in d.items()]
             ).to_csv(f"{a.out}/benchmark_selected_mevs.csv", index=False)
# quarterly expected vs observed downgrade rate, pooled over questions, for figure 2
allq = np.r_[trq, teq]
rows = []
for name in models:
    e1 = B.expected_vs_observed(P_tr[name], Ntr, trq); e2 = B.expected_vs_observed(P_te[name], Nte, teq)
    e = pd.concat([e1, e2]).groupby("quarter").sum(numeric_only=True)
    rows.append(pd.DataFrame({"model": name, "quarter": e.index, "observed": e["observed_down"] / e["n"],
                              "expected": e["expected_down"] / e["n"]}))
pd.concat(rows).to_csv(f"{a.out}/quarterly_downgrade_rates.csv", index=False)

# ---- allocation check on test quarters (proposed model)
alls = []
for t in teq:
    cur = df[df["max_yyyyqq"] == t][["obligor_id", "question", "lagged_response", "max_response"]]
    cur = cur.rename(columns={"lagged_response": "current_rating"})
    pred = predict_responses(jf, Mte.loc[[t]], cur[["obligor_id", "question", "current_rating"]])
    risk = default_risk_score(cur[["obligor_id", "question", "current_rating"]])
    rnd = risk.assign(risk_score=np.random.default_rng(int(t)).uniform(size=len(risk)))
    for tag, rk in (("risk score", risk), ("random order", rnd)):
        al = allocate_responses(pred, rk).merge(cur[["obligor_id", "question", "max_response"]],
                                                on=["obligor_id", "question"])
        al["ranking"], al["quarter"], al["risk_used"] = tag, t, al["risk_score"]
        alls.append(al)
al = pd.concat(alls)
al["actual_down"] = (al["max_response"] > al["current_rating"]).astype(int)
al["alloc_down"] = (al["allocated_response"] > al["current_rating"]).astype(int)
def auc(y, s):
    rk = rankdata(s); n1 = y.sum(); n0 = len(y) - n1
    return (rk[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
out = []
for tag, g in al.groupby("ranking"):
    g = g[g["current_rating"] < g["K"]]
    out.append({"ranking": tag, "obligor_questions": len(g), "actual_downgrades": int(g["actual_down"].sum()),
                "allocated_downgrades": int(g["alloc_down"].sum()),
                "base_rate": g["actual_down"].mean(),
                "precision_of_allocated": g.loc[g["alloc_down"] == 1, "actual_down"].mean(),
                "AUC_risk_score": auc(g["actual_down"].values, g["risk_used"].values)})
pd.DataFrame(out).to_csv(f"{a.out}/allocation_check.csv", index=False)
print(pd.DataFrame(out).round(3).to_string())
