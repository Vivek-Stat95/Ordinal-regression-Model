"""
From question responses to the counterparty credit grade (CG).

1. An analyst answers n qualitative questions and scores each response 1, 2, ..., K.
2. The weighted score is S_i = sum_q w_q * y_iq, with weights w_q >= 0 that sum to one.
3. A monotone calibration maps S_i to a non-financial PD.
4. The non-financial PD (optionally blended with a financial PD) maps to a grade
   on a master scale.

The weights, the calibration and the master scale belong to the lender. The defaults
below are illustrative assumptions, not estimates.
"""
import numpy as np
import pandas as pd
from scipy.special import expit, logit

# illustrative calibration: PD = Lambda(alpha + beta * (S - 1)); S = 1 is the best score
DEFAULT_ALPHA, DEFAULT_BETA = -6.0, 1.4
# illustrative master scale: upper PD bound of CG1 ... CG10
DEFAULT_MASTER_SCALE = [0.0010, 0.0025, 0.0050, 0.0100, 0.0200, 0.0400, 0.0800, 0.1600, 0.3200, 1.0]


def rescale_scores(y, K):
    """Map a score in 1..K to the common 1..4 range (use when questions differ in K)."""
    return 1.0 + 3.0 * (np.asarray(y, float) - 1.0) / (np.asarray(K, float) - 1.0)


def weighted_score(responses, weights, K=None, rescale=False):
    """
    responses : long DataFrame with obligor_id, question and a response column
                (name given by the 'response' attribute of the call, default 'response')
    weights   : dict question -> weight (normalised to sum to one here)
    Returns a Series of weighted scores indexed by obligor_id.
    """
    d = responses.copy()
    w = pd.Series(weights, dtype=float)
    w = w / w.sum()
    y = d["response"].astype(float)
    if rescale:
        y = pd.Series(rescale_scores(y, d["question"].map(K)), index=d.index)
    d["contrib"] = y * d["question"].map(w)
    return d.groupby("obligor_id")["contrib"].sum().rename("weighted_score")


def score_to_pd(score, alpha=DEFAULT_ALPHA, beta=DEFAULT_BETA, lo=1.0):
    """Monotone logistic calibration of the weighted score to a non-financial PD."""
    return expit(alpha + beta * (np.asarray(score, float) - lo))


def blend_pd(pd_nonfin, pd_fin=None, w_fin=0.0):
    """Optional blend with a financial PD on the log-odds scale. w_fin = 0 ignores it."""
    if pd_fin is None or w_fin == 0:
        return np.asarray(pd_nonfin, float)
    return expit((1 - w_fin) * logit(np.asarray(pd_nonfin, float)) + w_fin * logit(np.asarray(pd_fin, float)))


def pd_to_grade(pd_values, master_scale=DEFAULT_MASTER_SCALE):
    """Return integer grades 1..len(master_scale); a higher grade means a higher PD."""
    return np.searchsorted(np.asarray(master_scale), np.asarray(pd_values, float), side="left") + 1


def grade_obligors(responses, weights, K=None, rescale=False, alpha=DEFAULT_ALPHA,
                   beta=DEFAULT_BETA, master_scale=DEFAULT_MASTER_SCALE, pd_fin=None, w_fin=0.0):
    """Responses -> DataFrame with weighted_score, pd_nonfin, pd_final, grade (index obligor_id)."""
    s = weighted_score(responses, weights, K=K, rescale=rescale)
    p = score_to_pd(s.values, alpha, beta)
    pf = blend_pd(p, None if pd_fin is None else pd_fin.reindex(s.index).values, w_fin)
    return pd.DataFrame({"weighted_score": s.values, "pd_nonfin": p, "pd_final": pf,
                         "grade": pd_to_grade(pf, master_scale)}, index=s.index)
