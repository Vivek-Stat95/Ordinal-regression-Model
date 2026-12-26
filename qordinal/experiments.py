"""Lean comparison of B0, B1, B2 and B4 on one data set, used by the robustness experiments."""
import numpy as np
import pandas as pd
from scipy.optimize import brentq

from . import benchmarks as B
from .multi_question_model import common_factor_posterior, scenario_matrices
from .ordinal_mev_model import base_name
from .pipeline import fit_pipeline, mev_columns
from .simulate import TRUTH, simulate_panel_flex

TRUE_BASES = {q: {base_name(m) for m, _ in s["mevs"]} for q, s in TRUTH.items()}


def migration_rate(df):
    return float((df["max_response"] != df["lagged_response"]).mean())


def calibrate_migration(target, seed=1, **kw):
    """Find migration_scale that gives the target share of changed responses."""
    def gap(f):
        d = simulate_panel_flex(seed=seed, migration_scale=f, **kw)
        return migration_rate(d["long"]) - target
    return brentq(gap, 0.05, 4.0, xtol=0.01)


def run_comparison(long, mevs, n_train, truth, top_screen=10):
    """
    long   : long response panel; mevs: quarter x MEV DataFrame (index max_yyyyqq)
    truth  : truth dict from the simulator (for factor recovery)
    Returns one dict of metrics. Models are fitted on the first n_train quarters.
    """
    M = mevs
    quarters_all = np.sort(long["max_yyyyqq"].unique())
    train_end = int(quarters_all[n_train - 1])
    df = long.merge(M.reset_index(), on="max_yyyyqq")
    cands = list(M.columns)
    r = fit_pipeline(df, cands, top_screen=top_screen, train_end=train_end)
    sel, jf, sd, dtr = r["sel"], r["jf"], r["sign_dict"], r["df"]
    qs = sorted(sel)
    trq = sel[qs[0]]["quarters"]
    teq = quarters_all[n_train:]
    Mtr, Mte = M.loc[trq], M.loc[teq]
    Ntr = {q: sel[q]["N"] for q in qs}
    Kq = {q: sel[q]["K"] for q in qs}
    Nte = {q: B.counts_array(df, q, Kq[q], teq) for q in qs}
    Tn = len(trq)
    out = {"migration": migration_rate(long), "n_train": n_train}
    res = {}
    # B0
    tot_tr = tot_te = 0.0
    P_te = {}
    for q in qs:
        P0 = B.fit_b0(Ntr[q])
        tot_te += B.b0_quarter_loglik(P0, Nte[q]).sum()
        P_te[q] = np.tile(P0, (len(teq), 1, 1))
    res["B0"] = {"test_ll": tot_te, "P": P_te, "found": 0, "spur": 0, "bic": np.nan}
    # B1, B2
    for name in ("B1", "B2"):
        tot_tr = tot_te = 0.0; npar = 0; P_te = {}; found = spur = 0
        for q in qs:
            K = Kq[q]
            if name == "B1":
                f = B.fit_b1(Mtr, trq, Ntr[q], sd)
                mtr, mte, C, sg = B.b1_mu(f, Mtr), B.b1_mu(f, Mte), f["C"], f["sigma"]
                ll_tr = B.re_quarter_loglik(C, sg, mtr, Ntr[q]).sum(); npar += K * (K - 1) + len(f["gamma"]) + 2
            else:
                f = B.fit_re_model(dtr, q, K, trq, Ntr[q], cands, sd, spec="row", top_screen=top_screen,
                                   ranking=sel[q]["ranking"], null=sel[q]["null"])
                mte, C, sg = B.re_mu(f, Mte), f["C"], f["sigma"]
                ll_tr = f["loglik"]; npar += f["n_par"]
            tot_tr += ll_tr
            tot_te += B.re_quarter_loglik(C, sg, mte, Nte[q]).sum()
            P_te[q] = B.re_matrices(C, sg, mte)
            bs = {base_name(m) for m in f["mevs"]}
            found += len(TRUE_BASES[q] & bs); spur += len(bs - TRUE_BASES[q])
        res[name] = {"test_ll": tot_te, "P": P_te, "found": found, "spur": spur,
                     "bic": -2 * tot_tr + npar * np.log(Tn)}
    # B4
    jt, _ = B.joint_heldout(jf, Mte, Nte)
    Pj = scenario_matrices(jf, Mte)
    found = sum(len(TRUE_BASES[b["q"]] & {base_name(m) for m in b["mevs"]}) for b in jf["blocks"])
    spur = sum(len({base_name(m) for m in b["mevs"]} - TRUE_BASES[b["q"]]) for b in jf["blocks"])
    res["B4"] = {"test_ll": float(jt.sum()), "P": Pj, "found": found, "spur": spur,
                 "bic": -2 * jf["loglik"] + B.n_params_joint(jf) * np.log(Tn)}
    for name, v in res.items():
        eo = B.expected_vs_observed(v["P"], Nte, teq)
        out[f"{name}_gain"] = v["test_ll"] - res["B0"]["test_ll"]
        out[f"{name}_rmse"] = B.annual_rmse(eo)
        out[f"{name}_found"], out[f"{name}_spur"], out[f"{name}_bic"] = v["found"], v["spur"], v["bic"]
    # factor recovery on the training window
    cf = common_factor_posterior(jf)
    for key, tag in (("common_factor", "c_corr"), ("common_factor2", "c_corr2")):
        tc = truth.get(key)
        out[tag] = (np.nan if tc is None else
                    float(np.corrcoef(cf.values, tc.loc[cf.index].values)[0, 1]))
    out["a_mean"] = float(np.mean([b["a"] for b in jf["blocks"]]))
    out["b_mean"] = float(np.mean([b["b"] for b in jf["blocks"]]))
    return out
