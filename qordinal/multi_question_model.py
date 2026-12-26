"""
Multi-question extension of ordinal_mev_model.py (keep both files together).

For question q, quarter t:
    P(Y_{q,t+1} <= j | Y_qt = l) = logistic(C_q[l, j] - Z_qt)
    Z_qt = gamma_q' X_{q,t}  +  a_q * c_t  +  b_q * e_qt
           question-specific   common       question-specific
           MEVs                stress       noise
    c_t, e_qt ~ N(0,1) independent, a_q >= 0  (c_t = portfolio-wide stress)

Step 1  per-question MEV selection (each question's own data)
Step 2  diversity assignment: among near-equivalent combos (dBIC <= delta),
        prefer MEVs not already used by other questions
Step 3  joint fit of the common factor across all 8 questions
        (pooling makes the residual factor estimable even when each
         question alone has too few migrations)
Step 4  scenarios: MEV path + optional common-factor shock (c_shock),
        applied consistently to all questions

Data: long format, one row per obligor x question x quarter, with columns
    question, year, max_yyyyqq, max_response, lagged_response, <MEV columns>
If your responses are in wide format (one column per question), melt first.
Questions may have different numbers of categories (e.g. 1-3 and 1-4); K is
detected per question from its data, or pass K_map={"Q6": 3, ...} to fix it.
The highest category must be the WORST response for every question
(flip with K + 1 - x if needed). Common factor c_t is shared regardless of K.
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp
from numpy.polynomial.hermite_e import hermegauss

from .ordinal_mev_model import (prepare_data, build_X, fit, select_mevs, base_name,
                               trans_probs, explained_share)

QCOL = "question"
NODES_C, W_C = hermegauss(15); W_C = W_C / W_C.sum()
NODES_E, W_E = hermegauss(15); W_E = W_E / W_E.sum()


# ----------------------------------------------------------------------------
# Step 1: per-question selection
# ----------------------------------------------------------------------------
def per_question_selection(df, mev_candidates, sizes=(1, 2), top_screen=30,
                           expected_sign=None, max_corr=0.8, K_map=None, base_fn=base_name):
    """Returns dict q -> {quarters, N, K, model_df, null, ranking}."""
    all_quarters = np.sort(df["max_yyyyqq"].unique())
    res = {}
    for q in sorted(df[QCOL].unique()):
        dq = df[df[QCOL] == q]
        model_df, quarters, N = prepare_data(dq, K=(K_map or {}).get(q))
        K = N.shape[1]
        # align every question to the same quarter grid (empty quarters = 0 counts)
        Nf = np.zeros((len(all_quarters), K, K))
        Nf[np.searchsorted(all_quarters, quarters)] = N
        model_df["q_idx"] = np.searchsorted(all_quarters, model_df["max_yyyyqq"].values)
        null = fit(np.zeros((len(all_quarters), 0)), Nf, verbose=False)
        ranking, _ = select_mevs(df, all_quarters, Nf, mev_candidates, null, sizes=sizes,
                                 expected_sign=expected_sign, max_corr=max_corr, base_fn=base_fn,
                                 top_screen=top_screen)
        res[q] = {"quarters": all_quarters, "N": Nf, "K": K, "model_df": model_df,
                  "null": null, "ranking": ranking}
        best = ranking.iloc[0] if len(ranking) else None
        print(f"{q}: K={K}, obs={int(Nf.sum())}, migrations={int(Nf.sum() - np.trace(Nf.sum(0)))}, "
              f"best={None if best is None else best['mevs']}, "
              f"LR={None if best is None else round(best['LR_vs_null'], 2)}")
    return res


# ----------------------------------------------------------------------------
# Step 2: diversity assignment
# ----------------------------------------------------------------------------
LR_CRIT = {1: 3.84, 2: 5.99, 3: 7.81}   # 5% chi-square critical values


def _valid_pool(ranking, q, es, banned, require_sig):
    r = ranking.copy()
    if require_sig and len(r):
        r = r[r["LR_vs_null"] > r["mevs"].apply(lambda m: LR_CRIT[len(m)])]
    if len(r) and es:
        ok = [all(g != 0 and (not es.get(m, 0) or np.sign(g) == es[m])
                  for m, g in zip(mv, gm)) for mv, gm in zip(r["mevs"], r["gamma"])]
        r = r[ok]
    if len(r) and banned:
        r = r[[(q, mv) not in banned for mv in r["mevs"]]]
    return r


def diagnose_question(sel, q, expected_sign=None, banned=None, verbose=True):
    """Why does a question have no (valid) MEV? Counts candidates surviving each filter."""
    es, banned = expected_sign or {}, banned or set()
    full = sel[q]["ranking"]
    n0 = len(full)
    n_sign = len(_valid_pool(full, q, es, set(), False))
    n_sig = len(_valid_pool(full, q, {}, set(), True))
    n_both = len(_valid_pool(full, q, es, set(), True))
    n_final = len(_valid_pool(full, q, es, banned, True))
    if n0 == 0:
        reason = ("selection returned no combinations (all screened MEVs failed the sign / "
                  "correlation / same-series rules)")
    elif n_sign == 0:
        reason = f"all {n0} combinations have a wrong-signed or zero coefficient"
    elif n_both == 0:
        reason = f"{n_sign} have correct signs but none passes the LR test"
    elif n_final == 0:
        reason = "all valid combinations were rejected by the repair step"
    else:
        reason = "valid combinations exist"
    info = {"question": q, "ranking_rows": n0, "correct_signs": n_sign,
            "pass_LR_test": n_sig, "signs_and_LR": n_both, "after_bans": n_final,
            "reason": reason}
    if verbose:
        print(info)
    return info


def rescue_question(df, sel, q, mev_candidates, expected_sign=None, top_screen=80,
                    sizes=(1,), max_corr=0.8, base_fn=base_name):
    """
    Re-run selection for ONE question with a much wider screen (default: 80 candidates,
    single MEVs only -> fast) and replace its ranking in `sel`. Use when a question
    ended with no MEV. Then re-run fit_with_repair.
    """
    r, screened = select_mevs(df, sel[q]["quarters"], sel[q]["N"], mev_candidates,
                              sel[q]["null"], sizes=sizes, expected_sign=expected_sign,
                              max_corr=max_corr, top_screen=top_screen, base_fn=base_fn)
    sel[q]["ranking"] = r
    print(f"{q}: {len(r)} candidate(s) after rescue; best = "
          f"{tuple(r.iloc[0]['mevs']) if len(r) else None}")
    return r


def assign_diverse(sel, delta=2.0, delta_max=6.0, max_mev_uses=3, require_sig=True,
                   expected_sign=None, banned=None):
    """
    For each question, consider combos within `delta` BIC of its best (statistically
    near-equivalent). Choose the one with least overlap with MEVs already assigned,
    subject to: an exact combo is used by at most one question, and any single MEV
    by at most `max_mev_uses` questions. Widens to `delta_max` if needed.
    Questions with strongest evidence (largest best LR) choose first.
    expected_sign: only combos whose selection-stage coefficients all have the expected
                   sign (and are nonzero) are eligible.
    banned: set of (question, combo) pairs excluded (used by fit_with_repair).
    """
    es, banned = expected_sign or {}, banned or set()
    order = sorted(sel, key=lambda q: -(sel[q]["ranking"]["LR_vs_null"].max()
                                       if len(sel[q]["ranking"]) else -np.inf))
    uses, used_combos, out = {}, set(), []
    for q in order:
        full = sel[q]["ranking"].copy()
        orig_best = full["bic_T"].min() if len(full) else np.nan
        pool_note = ""
        r = _valid_pool(full, q, es, banned, require_sig)
        if not len(r) and require_sig:                      # tier 2: keep sign rule, drop LR test
            r = _valid_pool(full, q, es, banned, False)
            pool_note = "weak evidence: LR below 5% critical value (kept so question has an MEV)"
        if not len(r):
            d = diagnose_question(sel, q, es, banned, verbose=False)
            out.append({QCOL: q, "mevs": (), "dBIC_vs_best": np.nan, "LR_vs_null": np.nan,
                        "note": ("NO MEV: " + d["reason"] + " -> run rescue_question()")})
            continue
        best_bic = r["bic_T"].min()
        chosen = None
        for d in (delta, delta_max):
            cand = r[r["bic_T"] <= best_bic + d].copy()
            cand = cand[~cand["mevs"].isin(used_combos)]
            cand = cand[cand["mevs"].apply(lambda m: all(uses.get(v, 0) < max_mev_uses for v in m))]
            if len(cand):
                cand["overlap"] = cand["mevs"].apply(lambda m: sum(uses.get(v, 0) for v in m))
                chosen = cand.sort_values(["overlap", "bic_T"]).iloc[0]
                note = ("" if d == delta else f"widened to dBIC<={delta_max}")
                break
        if chosen is None:
            chosen, note = r.iloc[0], "constraints unmet -> best combo reused"
        for v in chosen["mevs"]:
            uses[v] = uses.get(v, 0) + 1
        used_combos.add(chosen["mevs"])
        note = "; ".join(x for x in (note, pool_note) if x)
        out.append({QCOL: q, "mevs": chosen["mevs"], "gamma": chosen["gamma"],
                    "dBIC_vs_best": chosen["bic_T"] - orig_best,
                    "LR_vs_null": chosen["LR_vs_null"], "note": note})
    table = pd.DataFrame(out).set_index(QCOL).loc[sorted(sel)]
    print("\nMEV usage across questions:", dict(sorted(uses.items(), key=lambda x: -x[1])))
    return table


# ----------------------------------------------------------------------------
# Step 2b: assign + joint fit with automatic repair of dead / wrong-sign MEVs
# ----------------------------------------------------------------------------
def fit_with_repair(df, sel, expected_sign, delta=2.0, delta_max=6.0, max_mev_uses=3,
                    max_iter=8):
    """
    Loop: assign -> joint fit (sign-bounded) -> any question with an MEV whose gamma
    ended at 0 (hit its sign bound) has that combination banned and gets the next
    best valid candidate. Candidates include single MEVs and pairs, ranked by BIC,
    so a one-MEV model wins automatically when the second MEV adds nothing.
    Returns (jf, assignment, repair_log).
    """
    banned, log = set(), []
    for it in range(max_iter):
        asg = assign_diverse(sel, delta, delta_max, max_mev_uses,
                             expected_sign=expected_sign, banned=banned)
        jf = joint_fit(df, sel, asg, expected_sign=expected_sign)
        dead = []
        for b in jf["blocks"]:
            if b["mevs"] and any(abs(g) < 1e-6 for g in b["gamma"]):
                dead.append((b["q"], tuple(b["mevs"]), np.round(b["gamma"], 4)))
        if not dead:
            asg["note"] = asg["note"].astype(str) + np.where(
                asg.index.isin([x[0] for x in log]), " [repaired]", "")
            print(f"Repair finished after {it + 1} fit(s); {len(log)} replacement(s).")
            return jf, asg, pd.DataFrame(log, columns=[QCOL, "rejected_combo", "gamma_at_joint_fit"])
        for q, combo, g in dead:
            banned.add((q, combo)); log.append((q, combo, g))
            print(f"  iteration {it + 1}: question {q} -> rejecting {combo} (gamma {g})")
    raise RuntimeError("repair did not converge; inspect repair log / relax constraints")


# ----------------------------------------------------------------------------
# Step 3: joint fit with common stress factor
# ----------------------------------------------------------------------------
def _setup(df, sel, assignment):
    qs = list(assignment.index)
    quarters = sel[qs[0]]["quarters"]
    blocks = []
    for q in qs:
        mevs = list(assignment.loc[q, "mevs"])
        X, mu, sd = build_X(df, quarters, mevs)
        f = fit(X, sel[q]["N"], theta_init=sel[q]["null"]["theta"], verbose=False)
        blocks.append({"q": q, "mevs": mevs, "X": X, "mu": mu, "sd": sd,
                       "N": sel[q]["N"], "C": f["C"], "gamma0": f["gamma"],
                       "sigma0": f["sigma"]})
    return blocks, quarters


def _unpack_joint(theta, blocks):
    i, out = 0, []
    for b in blocks:
        k = b["X"].shape[1]
        g = theta[i:i + k]; a = theta[i + k]; bq = np.exp(theta[i + k + 1])
        out.append((g, a, bq)); i += k + 2
    return out


def _q_loglik(b, g, a, bq):
    """T x Kc: log-lik of question at each common-factor node (e integrated)."""
    mu = b["X"] @ g if b["X"].shape[1] else np.zeros(b["N"].shape[0])
    z = mu[:, None, None] + a * NODES_C[None, :, None] + bq * NODES_E[None, None, :]
    logP = np.log(np.clip(trans_probs(b["C"], z), 1e-14, 1.0))          # T Kc Ke 4 4
    ll = np.einsum("tly,tcely->tce", b["N"], logP)
    return logsumexp(ll + np.log(W_E)[None, None, :], axis=2)


def _joint_negll(theta, blocks):
    tot = 0.0
    for b, (g, a, bq) in zip(blocks, _unpack_joint(theta, blocks)):
        tot = tot + _q_loglik(b, g, a, bq)                                # T x Kc
    return -logsumexp(tot + np.log(W_C)[None, :], axis=1).sum()


def joint_fit(df, sel, assignment, expected_sign=None):
    """
    Thresholds C_q are fixed at their per-question estimates (well identified from
    pooled counts); gamma_q, a_q, b_q are estimated jointly across all questions.
    expected_sign: dict {mev: +1/-1}. If given, gamma is bounded to that sign
    (+1 -> gamma >= 0, -1 -> gamma <= 0). A coefficient that ends at exactly 0
    means the MEV adds nothing once the other MEV is in -> a warning is printed.
    """
    es = expected_sign or {}
    blocks, quarters = _setup(df, sel, assignment)
    theta0, bounds = [], []
    for b in blocks:
        s = max(b["sigma0"], 0.2)
        sg = [es.get(m, 0) for m in b["mevs"]]
        g0 = [abs(g) * x if x else g for g, x in zip(b["gamma0"], sg)]
        theta0 += g0 + [s * 0.7, np.log(s * 0.7)]
        gb = [(0, 10) if x > 0 else (-10, 0) if x < 0 else (-10, 10) for x in sg]
        bounds += gb + [(0, 5), (np.log(1e-3), np.log(5))]
    res = minimize(_joint_negll, np.array(theta0), args=(blocks,), method="L-BFGS-B",
                   bounds=bounds, options={"maxiter": 3000, "maxfun": 200000})
    rows = []
    for b, (g, a, bq) in zip(blocks, _unpack_joint(res.x, blocks)):
        b.update(gamma=g, a=a, b=bq)
        for m, gv in zip(b["mevs"], g):
            if es.get(m, 0) and abs(gv) < 1e-6:
                print(f"  WARNING {b['q']}: {m} hit its sign bound (gamma=0) -> adds nothing "
                      f"given the other MEV; consider another combination.")
        tot_var = np.var(b["X"] @ g) + a ** 2 + bq ** 2 if len(g) else a ** 2 + bq ** 2
        rows.append({QCOL: b["q"], "mevs": tuple(b["mevs"]), "gamma": np.round(g, 3),
                     "loading_common_a": a, "idio_sd_b": bq,
                     "share_MEV": (np.var(b["X"] @ g) / tot_var) if len(g) else 0.0,
                     "share_common": a ** 2 / tot_var, "share_idio": bq ** 2 / tot_var})
    summary = pd.DataFrame(rows).set_index(QCOL)
    summary.insert(0, "K", [b["C"].shape[0] for b in blocks])
    print("converged:", res.success, " joint loglik:", round(-res.fun, 2))
    return {"blocks": blocks, "quarters": quarters, "theta": res.x,
            "loglik": -res.fun, "converged": res.success, "summary": summary}


def common_factor_posterior(jf):
    """E[c_t | data]: historical common stress index (for charts / sanity checks)."""
    tot = sum(_q_loglik(b, b["gamma"], b["a"], b["b"]) for b in jf["blocks"])
    p = np.exp(tot - tot.max(axis=1, keepdims=True)) * W_C
    p /= p.sum(axis=1, keepdims=True)
    return pd.Series(p @ NODES_C, index=jf["quarters"], name="common_factor")


# ----------------------------------------------------------------------------
# Step 4: scenarios
# ----------------------------------------------------------------------------
def scenario_matrices(jf, scenario, c_shock=None):
    """
    scenario: DataFrame, rows = scenario quarters, columns must include every MEV
              used by any question (same transformation as in the model).
    c_shock:  None -> integrate over the common factor (expected / central case)
              number -> common factor fixed at that value for all questions
                        (e.g. 1.28 = 1-in-10, 1.645 = 1-in-20, 2.33 = 1-in-100)
    Returns dict question -> (H, K_q, K_q) matrices, rows = current, cols = next.
    """
    out = {}
    for b in jf["blocks"]:
        H = len(scenario)
        mu = (((scenario[b["mevs"]] - b["mu"]) / b["sd"]).values @ b["gamma"]
              if b["mevs"] else np.zeros(H))
        if c_shock is None:
            z = mu[:, None, None] + b["a"] * NODES_C[None, :, None] + b["b"] * NODES_E[None, None, :]
            P = np.einsum("hcely,c,e->hly", trans_probs(b["C"], z), W_C, W_E)
        else:
            z = mu[:, None] + b["a"] * c_shock + b["b"] * NODES_E[None, :]
            P = np.einsum("hely,e->hly", trans_probs(b["C"], z), W_E)
        out[b["q"]] = P
    return out


def scenario_summary(jf, scenario, current_df, c_shock=None):
    """
    current_df: latest responses, columns [question, current_rating].
    Returns expected downgrade rate and expected response mix per question x quarter
    (6-quarter path: each quarter's expected mix feeds the next).
    """
    mats = scenario_matrices(jf, scenario, c_shock)
    rows = []
    for q, P in mats.items():
        K = P.shape[1]
        r = current_df.loc[current_df[QCOL] == q, "current_rating"].astype(int).values
        dist = np.bincount(r - 1, minlength=K)[:K] / max(len(r), 1)
        for h, name in enumerate(scenario.index):
            dg = float(dist @ np.array([P[h, l, l + 1:].sum() for l in range(K)]))
            dist = dist @ P[h]
            rows.append({QCOL: q, "K": K, "quarter": name, "expected_downgrade_rate": dg,
                         **{f"share_{k+1}": dist[k] for k in range(K)}})
    return pd.DataFrame(rows)
