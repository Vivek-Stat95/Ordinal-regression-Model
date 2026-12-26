"""
Ordinal transition model with MEV-driven quarter factor (random effects).
Works for any number of ordinal categories K (e.g. 1-3 or 1-4); K is taken
from the data (or passed explicitly). K must be the WORST response.

  spec="row" (default, recommended):
      P(Y_{t+1} <= j | Y_t = l, Z_t) = logistic(C[l, j] - Z_t)
      Each current response l has its OWN K-1 thresholds, so every row of the
      migration matrix matches its own persistence. Z_t shifts all rows
      together (one-factor migration model, Vasicek / Belkin style).

  spec="shared": a[l] + Z_t with one set of cuts shared by all rows
      (C[l, j] = cuts[j] - a[l]) -- too restrictive for sparse migrations.

  Z_t = gamma' X_t + sigma * u_t,  u_t ~ N(0,1), integrated out by quadrature.
  Positive Z = stress (pushes responses towards K).
"""
import itertools
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from numpy.polynomial.hermite_e import hermegauss

NODES, W = hermegauss(30)
W = W / W.sum()                    # expectation under N(0,1)


# ----------------------------------------------------------------------------
# 1. Data
# ----------------------------------------------------------------------------
def prepare_data(df, K=None):
    """K = number of response categories (None -> max response observed)."""
    cols = ["year", "max_yyyyqq", "max_response", "lagged_response"]
    m = df[cols].dropna().copy()
    m[cols] = m[cols].astype(int)
    if K is None:
        K = int(max(m["max_response"].max(), m["lagged_response"].max()))
    cats = list(range(1, K + 1))
    m = m[m["max_response"].isin(cats) & m["lagged_response"].isin(cats)].copy()
    quarters = np.sort(m["max_yyyyqq"].unique())
    m["q_idx"] = m["max_yyyyqq"].map({q: i for i, q in enumerate(quarters)})
    # Likelihood depends only on (quarter, current response, next response) counts
    N = np.zeros((len(quarters), K, K))
    np.add.at(N, (m["q_idx"].values, m["lagged_response"].values - 1,
                  m["max_response"].values - 1), 1)
    return m, quarters, N


def build_X(df, quarters, mev_cols):
    """Quarter-level standardized MEV matrix. Keep mu/sd for scenario projection."""
    if not mev_cols:
        return np.zeros((len(quarters), 0)), None, None
    mq = df.groupby("max_yyyyqq")[list(mev_cols)].first().reindex(quarters)
    if mq.isna().any().any():
        raise ValueError(f"Missing MEV values for {list(mev_cols)}")
    mu, sd = mq.mean(), mq.std()
    return ((mq - mu) / sd).values, mu, sd


# ----------------------------------------------------------------------------
# 2. Model
# ----------------------------------------------------------------------------
def n_base(spec, K):
    """Parameters before gamma: thresholds + log sigma."""
    return K * (K - 1) + 1 if spec == "row" else 2 * (K - 1) + 1


def thresholds(theta, spec, K):
    """theta -> K x (K-1) matrix C[l, j] of row-specific thresholds."""
    if spec == "row":
        t = theta[:K * (K - 1)].reshape(K, K - 1)
        return np.cumsum(np.c_[t[:, :1], np.exp(t[:, 1:])], axis=1)
    lag_eff = np.r_[0.0, np.cumsum(np.exp(theta[0:K - 1]))]
    cuts = np.cumsum(np.r_[theta[K - 1], np.exp(theta[K:2 * K - 2])])
    return cuts[None, :] - lag_eff[:, None]


def unpack(theta, k, spec, K):
    nb = n_base(spec, K)
    return thresholds(theta, spec, K), np.exp(theta[nb - 1]), theta[nb:nb + k]


def trans_probs(C, z):
    """C (K x K-1), z array (...) -> P(next | current), shape (..., K, K)."""
    K = C.shape[0]
    Cf = np.c_[np.full(K, -np.inf), C, np.full(K, np.inf)]          # K x (K+1)
    F = expit(Cf - np.asarray(z)[..., None, None])
    return F[..., 1:] - F[..., :-1]


def quarter_loglik_nodes(theta, X, N, spec):
    k, K = X.shape[1], N.shape[1]
    C, sigma, gamma = unpack(theta, k, spec, K)
    mu = X @ gamma if k else np.zeros(N.shape[0])
    z = mu[:, None] + sigma * NODES[None, :]                         # T x nodes
    logP = np.log(np.clip(trans_probs(C, z), 1e-14, 1.0))            # T x nodes x K x K
    return np.einsum("tly,tkly->tk", N, logP), z


def neg_marginal_loglik(theta, X, N, spec):
    ll_tk, _ = quarter_loglik_nodes(theta, X, N, spec)
    m = ll_tk.max(axis=1, keepdims=True)
    return -(m[:, 0] + np.log(np.exp(ll_tk - m) @ W)).sum()


def _init_theta(N, k, spec):
    K = N.shape[1]
    if spec == "row":
        M = N.sum(axis=0) + 0.5                       # smoothed pooled matrix
        cum = np.clip(np.cumsum(M, axis=1) / M.sum(axis=1, keepdims=True), 1e-4, 1 - 1e-4)
        C = logit(cum[:, :K - 1])
        C = np.maximum.accumulate(C + np.arange(K - 1) * 1e-3, axis=1)
        t = np.c_[C[:, :1], np.log(np.maximum(np.diff(C, axis=1), 1e-3))].ravel()
        return np.r_[t, np.log(0.5), np.zeros(k)]
    return np.r_[np.full(K - 1, np.log(3.0)), 1.5, np.full(K - 2, np.log(3.0)),
                 np.log(0.5), np.zeros(k)]


def _bounds(k, spec, K):
    if spec == "row":   # keeps thresholds finite when a cell is never observed
        b = ([(-15, 15)] + [(-7, 3.5)] * (K - 2)) * K
    else:
        b = [(-7, 3.5)] * (K - 1) + [(-15, 15)] + [(-7, 3.5)] * (K - 2)
    return b + [(np.log(1e-3), np.log(5))] + [(-10, 10)] * k


def fit(X, N, theta_init=None, spec="row", verbose=True):
    k, K = X.shape[1], N.shape[1]
    nb = n_base(spec, K)
    theta0 = _init_theta(N, k, spec)
    if theta_init is not None:                    # warm start from null model
        theta0[:nb] = theta_init[:nb]
    res = minimize(neg_marginal_loglik, theta0, args=(X, N, spec), method="L-BFGS-B",
                   bounds=_bounds(k, spec, K), options={"maxiter": 5000, "maxfun": 100000})
    T, n_par = N.shape[0], nb + k
    C, sigma, gamma = unpack(res.x, k, spec, K)
    out = {"theta": res.x, "spec": spec, "K": K, "converged": res.success,
           "loglik": -res.fun, "aic": 2 * res.fun + 2 * n_par,
           "bic_T": 2 * res.fun + n_par * np.log(T),
           "C": C, "sigma": sigma, "gamma": gamma}
    if verbose and sigma < 0.05:
        print("  note: sigma ~ 0 -> MEVs explain all detectable systematic variation"
              " (or data too sparse to see any residual)")
    return out


def baseline_matrix(fit_out):
    """Migration matrix at an average macro environment (MEVs at their mean)."""
    z = fit_out["sigma"] * NODES
    return np.einsum("kly,k->ly", trans_probs(fit_out["C"], z), W)


def posterior_z(theta, X, N, spec="row"):
    """Empirical-Bayes E[Z_t | data] -- replaces the old z_hat for charts."""
    ll_tk, z = quarter_loglik_nodes(theta, X, N, spec)
    p = np.exp(ll_tk - ll_tk.max(axis=1, keepdims=True)) * W
    p /= p.sum(axis=1, keepdims=True)
    return (p * z).sum(axis=1)


def explained_share(fit_out, X):
    """Share of systematic variance explained by the MEVs (pseudo R^2 for Z)."""
    v = np.var(X @ fit_out["gamma"]) if X.shape[1] else 0.0
    return v / (v + fit_out["sigma"] ** 2)


def diagnostics(model_df, N):
    """Run before MEV selection when null sigma ~ 0."""
    K = N.shape[1]
    labels = list(range(1, K + 1))
    counts = pd.DataFrame(N.sum(axis=0).astype(int), index=labels, columns=labels)
    counts.index.name = "current \\ next"
    print("Observed migration COUNTS (pooled over all quarters):")
    print(counts)
    d = model_df.assign(down=(model_df["max_response"] > model_df["lagged_response"]).astype(int),
                        up=(model_df["max_response"] < model_df["lagged_response"]).astype(int))
    print("\nDowngrade rate by year x current response (n in brackets):")
    g = d.groupby(["year", "lagged_response"]).agg(rate=("down", "mean"), n=("down", "size"))
    print((g["rate"].round(2).astype(str) + " (" + g["n"].astype(str) + ")")
          .unstack("lagged_response").fillna("-"))
    print("\nUpgrade rate by year (all responses):")
    print(d.groupby("year")["up"].mean().round(3).to_string())
    return counts


# ----------------------------------------------------------------------------
# 3. MEV selection
# ----------------------------------------------------------------------------
import re
_SUFFIX = re.compile(r"(_(yoy|qoq|4QMA|lag_\d+|diff|pct|level))+$", re.I)


def base_name(mev):
    """Underlying series of a transformed MEV: strips _yoy / _qoq / _4QMA / _lag_n suffixes.
    'MEV_GB_Government debt_yoy_4QMA_lag_2' and 'MEV_GB_Government debt_yoy' -> same base."""
    return _SUFFIX.sub("", str(mev))


def select_mevs(df, quarters, N, candidates, null_fit, sizes=(1, 2, 3),
                expected_sign=None, max_corr=0.8, top_screen=30, base_fn=base_name):
    """
    expected_sign: dict {mev: +1/-1}; +1 means higher MEV -> more stress.
    Step 1: screen candidates by |corr| with null-model posterior Z.
    Step 2: full joint fit for every combo of the screened set.
    """
    spec = null_fit["spec"]
    z_null = posterior_z(null_fit["theta"], np.zeros((len(quarters), 0)), N, spec)
    mq = df.groupby("max_yyyyqq")[candidates].first().reindex(quarters)
    corr = mq.apply(lambda s: np.corrcoef(s.values, z_null)[0, 1]).dropna()
    if expected_sign:
        corr = corr[[np.sign(corr[c]) == expected_sign.get(c, np.sign(corr[c])) for c in corr.index]]
    screened = corr.abs().sort_values(ascending=False).index[:top_screen].tolist()

    rows = []
    for size in sizes:
        for combo in itertools.combinations(screened, size):
            if size > 1 and base_fn is not None and len({base_fn(c) for c in combo}) < size:
                continue          # two transformations of the same underlying series
            if size > 1 and (mq[list(combo)].corr().abs().values[np.triu_indices(size, 1)] > max_corr).any():
                continue
            X, _, _ = build_X(df, quarters, combo)
            f = fit(X, N, theta_init=null_fit["theta"], spec=spec, verbose=False)
            if expected_sign and any(np.sign(g) != expected_sign.get(c, np.sign(g))
                                     for c, g in zip(combo, f["gamma"])):
                continue
            rows.append({"mevs": combo, "loglik": f["loglik"], "bic_T": f["bic_T"],
                         "LR_vs_null": 2 * (f["loglik"] - null_fit["loglik"]),
                         "sigma": f["sigma"], "explained_share": explained_share(f, X),
                         "gamma": np.round(f["gamma"], 3), "converged": f["converged"]})
    if not rows:
        return pd.DataFrame(columns=["mevs", "loglik", "bic_T", "LR_vs_null", "sigma",
                                     "explained_share", "gamma", "converged"]), screened
    return pd.DataFrame(rows).sort_values("bic_T").reset_index(drop=True), screened


def selection_stability(df, quarters, N, combos, n_boot=50, seed=0, spec="row"):
    """
    Block-bootstrap quarters (blocks of 4) and refit each finalist combo.
    A combo that wins <30% of resamples is not reliably better than its neighbours.
    """
    rng = np.random.default_rng(seed)
    T = len(quarters)
    Xs = {c: build_X(df, quarters, c)[0] for c in combos}
    full = {c: fit(Xs[c], N, spec=spec, verbose=False) for c in combos}
    wins = {c: 0 for c in combos}
    sign_ok = {c: 0 for c in combos}
    for _ in range(n_boot):
        starts = rng.integers(0, T - 3, size=int(np.ceil(T / 4)))
        idx = np.concatenate([np.arange(s, s + 4) for s in starts])[:T]
        bics = {}
        for c in combos:
            f = fit(Xs[c][idx], N[idx], theta_init=full[c]["theta"], spec=spec, verbose=False)
            bics[c] = f["bic_T"]
            sign_ok[c] += np.all(np.sign(f["gamma"]) == np.sign(full[c]["gamma"]))
        wins[min(bics, key=bics.get)] += 1
    return pd.DataFrame({"mevs": combos,
                         "win_rate": [wins[c] / n_boot for c in combos],
                         "sign_stability": [sign_ok[c] / n_boot for c in combos]}
                        ).sort_values("win_rate", ascending=False)


def validate_by_year(model_df, fit_out, X, quarters):
    """
    Expected vs observed downgrade RATES by year, using summed probabilities
    (argmax predicts 'no change' for almost everyone when migrations are sparse).
    """
    K = fit_out["K"]
    mu_z = X @ fit_out["gamma"] if X.shape[1] else np.zeros(len(quarters))
    z = mu_z[:, None] + fit_out["sigma"] * NODES[None, :]
    P = np.einsum("tkly,k->tly", trans_probs(fit_out["C"], z), W)
    p_down = np.stack([P[:, l, l + 1:].sum(axis=1) for l in range(K)], axis=1)
    d = model_df.copy()
    d["p_downgrade"] = p_down[d["q_idx"].values, d["lagged_response"].values - 1]
    d["actual_downgrade"] = (d["max_response"] > d["lagged_response"]).astype(int)
    out = d.groupby("year").agg(obs=("actual_downgrade", "sum"),
                                expected=("p_downgrade", "sum"),
                                n=("actual_downgrade", "size")).reset_index()
    out["observed_rate"] = out["obs"] / out["n"]
    out["expected_rate"] = out["expected"] / out["n"]
    return out


# ----------------------------------------------------------------------------
# 4. Scenario projection
# ----------------------------------------------------------------------------
def scenario_transition_matrices(fit_out, scenario_mevs, mu, sd, z_shock=0.0):
    """
    scenario_mevs: DataFrame (rows = scenario quarters, cols = selected MEVs,
                   same transformation as in the model).
    z_shock: extra stress on the unexplained part, in sigma units (0 = MEVs only).
    Returns (P (H,K,K) rows=current, cols=next; z_mean (H,)).
    """
    Xs = ((scenario_mevs[list(mu.index)] - mu) / sd).values
    z_mean = Xs @ fit_out["gamma"] + z_shock * fit_out["sigma"]
    z = z_mean[:, None] + fit_out["sigma"] * NODES[None, :]
    return np.einsum("hkly,k->hly", trans_probs(fit_out["C"], z), W), z_mean
