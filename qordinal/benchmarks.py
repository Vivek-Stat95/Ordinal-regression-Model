"""
Benchmark models and held-out evaluation.

All models are fitted on a training window and scored on later quarters.
Log-likelihoods are for the observed transitions given the current responses.
Within one quarter, obligors share the latent factor, so the quarter likelihood
is E_z[ prod_ly P_ly(z)^N_ly ] for every model (the multinomial constant is omitted).

B0  pooled, time-invariant transition matrix (no macro information)
B1  two-stage model: free quarter factor with N(0,1) prior, then OLS on two MEVs
B2  single-question random-effects model, row thresholds, no common factor
B3  as B2 with one shared threshold set (lag enters as an additive shift)
B4  proposed joint model: B2 plus a common factor across questions, with
    diversity constraints and sign bounds
"""
import itertools
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp

from .ordinal_mev_model import (NODES, W, prepare_data, build_X, fit, select_mevs, base_name,
                                trans_probs, thresholds, _init_theta, _bounds)
from .multi_question_model import _q_loglik, W_C, _valid_pool, QCOL


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def counts_array(df, q, K, quarters):
    """Count array (T, K, K) for question q on the given quarter grid."""
    dq = df[(df[QCOL] == q) & (df["max_yyyyqq"].isin(quarters))]
    _, qs, N = prepare_data(dq, K=K)
    out = np.zeros((len(quarters), K, K))
    out[np.searchsorted(quarters, qs)] = N
    return out


def re_quarter_loglik(C, sigma, mu_z, N):
    """Per-quarter log-likelihood of a random-effects model, shape (T,)."""
    z = np.asarray(mu_z)[:, None] + sigma * NODES[None, :]
    logP = np.log(np.clip(trans_probs(C, z), 1e-14, 1.0))
    ll = np.einsum("tly,tkly->tk", N, logP)
    return logsumexp(ll + np.log(W)[None, :], axis=1)


def re_matrices(C, sigma, mu_z):
    """Marginal transition matrices (T, K, K) with the residual factor integrated out."""
    z = np.asarray(mu_z)[:, None] + sigma * NODES[None, :]
    return np.einsum("tkly,k->tly", trans_probs(C, z), W)


def downgrade_prob(P):
    """P (..., K, K) -> probability of moving to a worse response, shape (..., K)."""
    K = P.shape[-1]
    return np.stack([P[..., l, l + 1:].sum(axis=-1) for l in range(K)], axis=-1)


# ----------------------------------------------------------------------------
# B0
# ----------------------------------------------------------------------------
def fit_b0(N_train, smooth=0.5):
    M = N_train.sum(axis=0) + smooth
    return M / M.sum(axis=1, keepdims=True)


def b0_quarter_loglik(P, N):
    return (N * np.log(P)[None]).sum(axis=(1, 2))


# ----------------------------------------------------------------------------
# B1  two-stage
# ----------------------------------------------------------------------------
def fit_free_z(N):
    """MAP fit of thresholds and one free Z_t per quarter under an N(0,1) prior."""
    T, K = N.shape[0], N.shape[1]
    nb = K * (K - 1)
    x0 = np.r_[_init_theta(N, 0, "row")[:nb], np.zeros(T)]

    def obj(x):
        C, z = thresholds(x[:nb], "row", K), x[nb:]
        logP = np.log(np.clip(trans_probs(C, z), 1e-14, 1.0))
        return -(N * logP).sum() + 0.5 * z @ z

    bnds = _bounds(0, "row", K)[:nb] + [(-6, 6)] * T
    r = minimize(obj, x0, method="L-BFGS-B", bounds=bnds, options={"maxiter": 3000})
    return thresholds(r.x[:nb], "row", K), r.x[nb:]


def fit_b1(M_train, quarters, N, expected_sign, top=15, max_corr=0.8):
    """
    Stage 1: free Z_t.  Stage 2: best two-MEV OLS (correct signs, distinct series).
    Returns dict with C, sigma (residual sd), intercept, gamma, mevs, mu, sd, z_hat.
    """
    C, z_hat = fit_free_z(N)
    cands = list(M_train.columns)
    X_all = (M_train - M_train.mean()) / M_train.std()
    corr = X_all.apply(lambda s: np.corrcoef(s.values, z_hat)[0, 1]).dropna()
    corr = corr[[np.sign(corr[c]) == expected_sign.get(c, np.sign(corr[c])) for c in corr.index]]
    pool = corr.abs().sort_values(ascending=False).index[:top].tolist()
    best = None
    for size in (2, 1):
        for combo in itertools.combinations(pool, size):
            if size > 1 and len({base_name(c) for c in combo}) < size:
                continue
            if size > 1 and abs(np.corrcoef(X_all[list(combo)].values.T)[0, 1]) > max_corr:
                continue
            A = np.c_[np.ones(len(z_hat)), X_all[list(combo)].values]
            beta = np.linalg.lstsq(A, z_hat, rcond=None)[0]
            if any(np.sign(b) != expected_sign.get(c, np.sign(b)) for c, b in zip(combo, beta[1:])):
                continue
            sse = ((z_hat - A @ beta) ** 2).sum()
            if best is None or sse < best[0]:
                best = (sse, combo, beta)
        if best is not None:
            break
    sse, combo, beta = best
    T = len(z_hat)
    s = np.sqrt(sse / max(T - len(beta), 1))
    return {"C": C, "sigma": s, "intercept": beta[0], "gamma": beta[1:], "mevs": list(combo),
            "mu": M_train[list(combo)].mean(), "sd": M_train[list(combo)].std(), "z_hat": z_hat}


def b1_mu(f, M):
    X = ((M[f["mevs"]] - f["mu"]) / f["sd"]).values
    return f["intercept"] + X @ f["gamma"]


# ----------------------------------------------------------------------------
# B2 / B3  single-question random-effects models
# ----------------------------------------------------------------------------
def pick_best(ranking, q, expected_sign):
    """Best-BIC combination that passes the LR test and the sign rule; weak fallback."""
    r = _valid_pool(ranking, q, expected_sign, set(), True)
    if not len(r):
        r = _valid_pool(ranking, q, expected_sign, set(), False)
    return tuple(r.iloc[0]["mevs"]) if len(r) else ()


def fit_re_model(df_train, q, K, quarters, N, cands, expected_sign, spec="row",
                 top_screen=15, sizes=(1, 2), ranking=None, null=None):
    """Select (if ranking is None) and fit one single-question model. Returns dict."""
    if null is None:
        null = fit(np.zeros((len(quarters), 0)), N, spec=spec, verbose=False)
    if ranking is None:
        ranking, _ = select_mevs(df_train, quarters, N, cands, null, sizes=sizes,
                                 expected_sign=expected_sign, top_screen=top_screen)
    mevs = pick_best(ranking, q, expected_sign)
    X, mu, sd = build_X(df_train, quarters, mevs)
    f = fit(X, N, theta_init=null["theta"], spec=spec, verbose=False)
    k = len(mevs)
    f.update(mevs=list(mevs), mu=mu, sd=sd, n_par=len(f["theta"]))
    return f


def re_mu(f, M):
    if not f["mevs"]:
        return np.zeros(len(M))
    return (((M[f["mevs"]] - f["mu"]) / f["sd"]).values) @ f["gamma"]


# ----------------------------------------------------------------------------
# B4  joint model on held-out quarters
# ----------------------------------------------------------------------------
def joint_heldout(jf, M_test, N_test):
    """
    jf      : fitted joint model (training window)
    M_test  : DataFrame, index = test quarters, columns include all model MEVs
    N_test  : dict question -> (T, K, K) counts
    Returns (joint per-quarter loglik, dict of per-question marginal per-quarter loglik).
    """
    tot, marg = 0.0, {}
    for b in jf["blocks"]:
        bt = dict(b)
        bt["X"] = (((M_test[b["mevs"]] - b["mu"]) / b["sd"]).values if b["mevs"]
                   else np.zeros((len(M_test), 0)))
        bt["N"] = N_test[b["q"]]
        ll = _q_loglik(bt, b["gamma"], b["a"], b["b"])
        marg[b["q"]] = logsumexp(ll + np.log(W_C)[None, :], axis=1)
        tot = tot + ll
    return logsumexp(tot + np.log(W_C)[None, :], axis=1), marg


def n_params_joint(jf):
    out = 0
    for b in jf["blocks"]:
        K = b["C"].shape[0]
        out += K * (K - 1) + len(b["mevs"]) + 2
    return out


# ----------------------------------------------------------------------------
# error metrics
# ----------------------------------------------------------------------------
def expected_vs_observed(P_by_q, N_by_q, quarters):
    """
    P_by_q : dict q -> (T, K, K) marginal transition matrices
    N_by_q : dict q -> (T, K, K) observed counts
    Returns a long DataFrame: question, quarter, n, observed_down, expected_down.
    """
    rows = []
    for q in N_by_q:
        N, P = N_by_q[q], P_by_q[q]
        K = N.shape[1]
        pdown = downgrade_prob(P)                                   # T x K
        n_row = N.sum(axis=2)                                       # T x K
        obs = np.stack([N[:, l, l + 1:].sum(axis=1) for l in range(K)], axis=1).sum(axis=1)
        rows.append(pd.DataFrame({"question": q, "quarter": quarters, "n": n_row.sum(axis=1),
                                  "observed_down": obs,
                                  "expected_down": (n_row * pdown).sum(axis=1)}))
    return pd.concat(rows, ignore_index=True)


def annual_rmse(eo):
    """RMSE of annual downgrade rates across question x year cells (in percentage points)."""
    d = eo.assign(year=eo["quarter"] // 100).groupby(["question", "year"]).sum(numeric_only=True)
    err = (d["expected_down"] - d["observed_down"]) / d["n"]
    return 100 * float(np.sqrt((err ** 2).mean()))
