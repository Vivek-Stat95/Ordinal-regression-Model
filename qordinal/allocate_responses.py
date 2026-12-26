"""
Scenario-sensitive predicted responses per obligor (allocation method).

Why: argmax almost always returns the current response, because "stay" is the
single most likely outcome even under stress. Instead, each obligor gets a
fixed position v_i in (0,1) within its (question, current response) group,
based on how risky it is relative to its peers. Under each scenario, the
predicted response is the category whose cumulative probability band contains v_i:

    predicted_response = smallest j such that P(Y <= j | scenario) >= v_i

This is the ordinal model's own latent-variable logic (v_i plays the role of
the obligor's idiosyncratic shock), so:
  * counts per response match the model's expected counts (within rounding)
  * a more severe scenario can only move an obligor to the same or worse
    response, never better (monotone and consistent across scenarios)
  * the riskiest obligors in each group move first

Inputs: `pred` from predict_responses(...)  (columns: obligor_id, question,
current_rating, scenario, K, p1..pK).
"""
import numpy as np
import pandas as pd

ID = "obligor_id"


def default_risk_score(current_df, id_col=ID, seed=42):
    """
    Risk ranking used when you have no external score: an obligor's average
    position across its OTHER questions (scaled 0-1, higher = worse), with a
    fixed random tie-break so results are reproducible.
    Replace with a PD / internal rating / financial score if you have one.
    """
    d = current_df.copy()
    K = d.groupby("question")["current_rating"].transform("max")
    d["pos"] = (d["current_rating"] - 1) / (K - 1)
    tot = d.groupby(id_col)["pos"].transform("sum")
    cnt = d.groupby(id_col)["pos"].transform("count")
    d["risk_score"] = np.where(cnt > 1, (tot - d["pos"]) / (cnt - 1).clip(lower=1), 0.5)
    rng = np.random.default_rng(seed)
    d["risk_score"] += rng.uniform(0, 1e-6, len(d))        # tie-break only
    return d[[id_col, "question", "risk_score"]]


def allocate_responses(pred, risk_df, id_col=ID):
    """
    pred    : output of predict_responses (one row per obligor x question x scenario)
    risk_df : [obligor_id, question, risk_score], higher score = riskier
    Adds column 'allocated_response' (scenario-sensitive predicted response).
    """
    d = pred.merge(risk_df, on=[id_col, "question"], how="left")
    d["risk_score"] = d["risk_score"].fillna(0.5)

    # fixed position v_i within (question, current response) group: riskiest -> near 1
    base = d.drop_duplicates([id_col, "question"])[[id_col, "question", "current_rating", "risk_score"]].copy()
    base["rank"] = base.groupby(["question", "current_rating"])["risk_score"].rank(method="first", ascending=True)
    base["n"] = base.groupby(["question", "current_rating"])["rank"].transform("max")
    base["v"] = (base["rank"] - 0.5) / base["n"]
    d = d.merge(base[[id_col, "question", "v"]], on=[id_col, "question"])

    pcols = sorted([c for c in d.columns if c.startswith("p") and c[1:].isdigit()],
                   key=lambda c: int(c[1:]))
    P = d[pcols].fillna(0.0).values
    cdf = np.cumsum(P, axis=1)
    cdf[:, -1] = 1.0 + 1e-12                                   # guard rounding
    alloc = (cdf < d["v"].values[:, None]).sum(axis=1) + 1
    d["allocated_response"] = np.minimum(alloc, d["K"].values)
    d["allocated_change"] = d["allocated_response"] - d["current_rating"]
    d["allocated_move"] = np.select([d["allocated_change"] > 0, d["allocated_change"] < 0],
                                    ["downgrade", "upgrade"], "no change")
    return d.drop(columns=["v"])


def allocation_summary(alloc):
    """Downgrades / upgrades per question x scenario, allocated vs model-expected."""
    s = alloc.groupby(["question", "scenario"]).agg(
        n=("allocated_response", "size"),
        allocated_downgrades=("allocated_change", lambda x: (x > 0).sum()),
        allocated_upgrades=("allocated_change", lambda x: (x < 0).sum()),
        expected_downgrades=("p_downgrade", "sum"))
    s["allocated_downgrade_rate"] = s["allocated_downgrades"] / s["n"]
    s["expected_downgrade_rate"] = s["expected_downgrades"] / s["n"]
    return s.reset_index()


def migration_table(alloc, question, scenario):
    """Current vs allocated response cross-tab for one question and scenario."""
    a = alloc[(alloc["question"] == question) & (alloc["scenario"] == scenario)]
    return pd.crosstab(a["current_rating"], a["allocated_response"],
                       rownames=["current"], colnames=["predicted"])
