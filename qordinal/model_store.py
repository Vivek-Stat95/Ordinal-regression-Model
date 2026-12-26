"""
Save / load the fitted multi-question model so scenarios, predictions and
allocations can be run later on new data WITHOUT re-running MEV selection or
estimation.

Everything needed for prediction is stored in one human-readable JSON file:
  per question: K, selected MEVs, MEV mean/sd used for standardisation,
                gamma, common loading a, idiosyncratic sd b, threshold matrix C
  plus:         fit metadata, estimation window, joint log-likelihood,
                historical common stress factor (for reference)

Usage (after joint_fit):
    save_model(jf, "model_v1.json", notes="Dec-2026 fit, 8 questions")

Later, in a fresh notebook (no data or fitting needed):
    from qordinal.model_store import *
    jf = load_model("model_v1.json")
    pred, alloc = run_saved_model(jf, scen_table, current, c_shock=None)
"""
import json
import datetime as _dt
import numpy as np
import pandas as pd

from .multi_question_model import scenario_matrices, scenario_summary, common_factor_posterior
from .allocate_responses import default_risk_score, allocate_responses, allocation_summary

FORMAT_VERSION = 1


def _py(x):
    """numpy -> plain python for JSON."""
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    return x


# ----------------------------------------------------------------------------
# Save
# ----------------------------------------------------------------------------
def save_model(jf, path, notes="", assignment=None):
    """
    jf         : output of joint_fit(...)
    path       : e.g. "model_v1.json"
    assignment : optional output of assign_diverse (kept for audit trail)
    """
    questions = []
    for b in jf["blocks"]:
        questions.append({
            "question": _py(b["q"]),
            "K": int(b["C"].shape[0]),
            "mevs": list(b["mevs"]),
            "mev_mean": {m: float(b["mu"][m]) for m in b["mevs"]},
            "mev_sd": {m: float(b["sd"][m]) for m in b["mevs"]},
            "gamma": {m: float(g) for m, g in zip(b["mevs"], b["gamma"])},
            "a_common": float(b["a"]),
            "b_idio": float(b["b"]),
            "thresholds_C": b["C"].tolist(),      # rows = current response, cols = j = 1..K-1
        })

    try:
        cf = common_factor_posterior(jf)
        common = {str(k): float(v) for k, v in cf.items()}
    except Exception:
        common = None

    out = {
        "format_version": FORMAT_VERSION,
        "saved_at": _dt.datetime.now().isoformat(timespec="seconds"),
        "notes": notes,
        "estimation_window": [str(jf["quarters"][0]), str(jf["quarters"][-1])],
        "n_quarters": int(len(jf["quarters"])),
        "joint_loglik": float(jf["loglik"]),
        "converged": bool(jf["converged"]),
        "model": "Z_qt = gamma_q' X_std + a_q c_t + b_q e_qt;  P(Y<=j|l) = logistic(C[l,j] - Z)",
        "questions": questions,
        "historical_common_factor": common,
    }
    if assignment is not None:
        out["mev_assignment"] = (assignment.reset_index()
                                 .assign(mevs=lambda d: d["mevs"].apply(list))
                                 .drop(columns=[c for c in ["gamma"] if c in assignment.columns],
                                       errors="ignore")
                                 .to_dict(orient="records"))
    with open(path, "w") as f:
        json.dump(out, f, indent=2, default=_py)
    print(f"Saved {len(questions)} questions to {path}")
    return path


# ----------------------------------------------------------------------------
# Load
# ----------------------------------------------------------------------------
def load_model(path):
    """
    Rebuilds the same structure as joint_fit's output (the parts prediction
    needs), so scenario_matrices / scenario_summary / predict_responses work
    unchanged.
    """
    with open(path) as f:
        s = json.load(f)
    blocks = []
    for q in s["questions"]:
        mevs = q["mevs"]
        blocks.append({
            "q": q["question"],
            "mevs": mevs,
            "mu": pd.Series(q["mev_mean"], dtype=float)[mevs] if mevs else None,
            "sd": pd.Series(q["mev_sd"], dtype=float)[mevs] if mevs else None,
            "gamma": np.array([q["gamma"][m] for m in mevs], dtype=float),
            "a": float(q["a_common"]),
            "b": float(q["b_idio"]),
            "C": np.array(q["thresholds_C"], dtype=float),
        })
    print(f"Loaded model saved {s['saved_at']} ({s['notes']}); "
          f"window {s['estimation_window'][0]}-{s['estimation_window'][1]}, "
          f"{len(blocks)} questions")
    return {"blocks": blocks, "meta": {k: v for k, v in s.items() if k != "questions"}}


def required_mevs(jf):
    """MEV columns a scenario table must contain."""
    return sorted({m for b in jf["blocks"] for m in b["mevs"]})


def parameter_table(jf):
    """One row per question: readable summary of the stored parameters."""
    rows = []
    for b in jf["blocks"]:
        rows.append({"question": b["q"], "K": b["C"].shape[0],
                     "mevs": ", ".join(b["mevs"]),
                     "gamma": ", ".join(f"{g:.3f}" for g in b["gamma"]),
                     "a_common": round(b["a"], 3), "b_idio": round(b["b"], 3)})
    return pd.DataFrame(rows)


def verify_saved(jf_original, jf_loaded, scen_table, tol=1e-10):
    """Check that the loaded model reproduces the original's scenario matrices exactly."""
    A = scenario_matrices(jf_original, scen_table)
    B = scenario_matrices(jf_loaded, scen_table)
    diff = max(np.abs(A[q] - B[q]).max() for q in A)
    print("max abs difference in scenario probabilities:", diff)
    assert diff < tol, "loaded model does not reproduce the original"
    return diff


# ----------------------------------------------------------------------------
# Prediction (same logic as the notebook cells)
# ----------------------------------------------------------------------------
def predict_responses(jf, scen_table, current_df, c_shock=None):
    """
    scen_table : rows = scenario names, columns = required_mevs(jf)
    current_df : columns [obligor_id, question, current_rating]
    One row per obligor x question x scenario, each scenario applied separately.
    """
    missing = [m for m in required_mevs(jf) if m not in scen_table.columns]
    if missing:
        raise ValueError(f"scenario table is missing MEVs: {missing}")
    mats = scenario_matrices(jf, scen_table, c_shock)
    out = []
    for q, P in mats.items():
        cur = current_df[current_df["question"] == q]
        if cur.empty:
            continue
        r = cur["current_rating"].astype(int).values
        K = P.shape[1]
        if (r < 1).any() or (r > K).any():
            raise ValueError(f"question {q}: current responses outside 1..{K}")
        for h, s in enumerate(scen_table.index):
            p = P[h, r - 1]
            d = cur.copy()
            d["scenario"], d["K"] = s, K
            for j in range(K):
                d[f"p{j+1}"] = p[:, j]
            d["predicted_response"] = p.argmax(axis=1) + 1
            d["expected_response"] = p @ np.arange(1, K + 1)
            d["p_downgrade"] = [p[i, ri:].sum() for i, ri in enumerate(r)]
            out.append(d)
    return pd.concat(out, ignore_index=True)


def run_saved_model(jf, scen_table, current_df, c_shock=None, risk_df=None,
                    out_prefix=None):
    """
    Full pipeline on a saved model: probabilities -> allocated responses.
    risk_df: optional [obligor_id, question, risk_score]; default = other-question score.
    """
    pred = predict_responses(jf, scen_table, current_df, c_shock)
    risk = risk_df if risk_df is not None else default_risk_score(current_df)
    alloc = allocate_responses(pred, risk)
    if out_prefix:
        alloc.to_csv(f"{out_prefix}_allocated_responses.csv", index=False)
        allocation_summary(alloc).to_csv(f"{out_prefix}_allocation_summary.csv", index=False)
    return pred, alloc
