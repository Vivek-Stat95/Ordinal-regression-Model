"""
Synthetic data generator with a known data-generating process.

The portfolio panel and the macro series are simulated. No confidential data is used.
Ground truth (true MEVs, coefficients, thresholds, common factor) is returned so that
selection and estimation can be checked against it.

Design
------
* 3 regions x 11 macro variables = 33 base series, quarterly, driven by one macro factor
  with two stress episodes. Four transformations of each give 132 candidate MEVs.
* 8 questions (5 with K = 4 categories, 3 with K = 3). Each question has its own true MEVs.
* Z_qt = gamma_q' X_std + a_q c_t + b_q e_qt, with c_t and e_qt iid N(0, 1).
* Obligors carry a persistent frailty w_i shared by all questions. The fitted model
  ignores it, so the data are mildly misspecified relative to the model.
"""
import numpy as np
import pandas as pd
from scipy.special import expit, logit

REGIONS = ["GB", "US", "EU"]
# variable: (direction under stress, kind). kind "rate" -> level in percent, "growth" -> log level
VARIABLES = {
    "GDP": (-1, "growth"), "Unemployment": (+1, "rate"), "CPI": (+1, "growth"),
    "Policy rate": (+1, "rate"), "Government debt": (+1, "growth"),
    "House prices": (-1, "growth"), "Equity": (-1, "growth"), "Retail sales": (-1, "growth"),
    "Exports": (-1, "growth"), "Real income": (-1, "growth"), "Oil": (+1, "growth"),
}
TRANSFORMS = ["yoy", "yoy_4QMA", "yoy_lag_1", "yoy_4QMA_lag_2"]

# true model per question: list of (MEV column, gamma), common loading a, idiosyncratic sd b
TRUTH = {
    "Q1": dict(K=4, mevs=[("MEV_GB_Unemployment_yoy", 0.80), ("MEV_US_House prices_yoy", -0.50)], a=0.35, b=0.25),
    "Q2": dict(K=4, mevs=[("MEV_US_GDP_yoy_4QMA", -0.70), ("MEV_EU_Government debt_yoy", 0.40)], a=0.30, b=0.30),
    "Q3": dict(K=4, mevs=[("MEV_EU_Unemployment_yoy", 0.80)], a=0.40, b=0.20),
    "Q4": dict(K=4, mevs=[("MEV_GB_Equity_yoy_lag_1", -0.70), ("MEV_US_Policy rate_yoy", 0.40)], a=0.25, b=0.30),
    "Q5": dict(K=4, mevs=[("MEV_US_Retail sales_yoy_4QMA", -0.60), ("MEV_GB_CPI_yoy", 0.40)], a=0.35, b=0.25),
    "Q6": dict(K=3, mevs=[("MEV_EU_GDP_yoy", -0.80)], a=0.30, b=0.25),
    "Q7": dict(K=3, mevs=[("MEV_US_Unemployment_yoy_4QMA", 0.70), ("MEV_EU_Exports_yoy", -0.40)], a=0.40, b=0.20),
    "Q8": dict(K=3, mevs=[("MEV_GB_Real income_yoy_lag_1", -0.70)], a=0.30, b=0.30),
}

# row l holds P(next = 1..K | current = l) at Z = 0
P0 = {
    4: np.array([[0.900, 0.080, 0.015, 0.005],
                 [0.070, 0.850, 0.070, 0.010],
                 [0.020, 0.080, 0.820, 0.080],
                 [0.010, 0.020, 0.120, 0.850]]),
    3: np.array([[0.910, 0.070, 0.020],
                 [0.080, 0.840, 0.080],
                 [0.020, 0.100, 0.880]]),
}


def true_thresholds(K):
    cum = np.cumsum(P0[K], axis=1)[:, :K - 1]
    return logit(cum)


def quarter_labels(start_year, n):
    """yyyyqq labels at quarter end: 201503, 201506, 201509, 201512, ..."""
    out, y, q = [], start_year, 1
    for _ in range(n):
        out.append(y * 100 + 3 * q)
        q += 1
        if q == 5:
            q, y = 1, y + 1
    return out


def simulate_macro(rng, start_year=2011, n_quarters=56, episodes=None):
    """Return a DataFrame of base-series levels (rows = quarters from start_year Q1)."""
    labels = quarter_labels(start_year, n_quarters)
    t = np.arange(n_quarters)
    # macro stress factor: calm AR(1) plus two stress episodes (2018-19 and 2022-23)
    m = np.zeros(n_quarters)
    for i in range(1, n_quarters):
        m[i] = 0.7 * m[i - 1] + rng.normal(0, 0.35)
    if episodes is None:
        episodes = [(4 * (2018 - start_year) + 2.5, 3.0, 1.8), (4 * (2022 - start_year) + 1.5, 3.0, 2.2)]
    for centre, width, height in episodes:
        m += height * np.exp(-0.5 * ((t - centre) / width) ** 2)
    cols = {}
    for r_i, reg in enumerate(REGIONS):
        for v_i, (var, (direction, kind)) in enumerate(VARIABLES.items()):
            load = direction * rng.uniform(0.4, 1.0)             # positive = moves with stress
            idio = np.zeros(n_quarters)
            for i in range(1, n_quarters):
                idio[i] = 0.5 * idio[i - 1] + rng.normal(0, 0.6)
            driver = load * m + idio
            if kind == "growth":                                   # quarterly log growth
                g = 0.005 + 0.004 * driver
                cols[f"{reg}_{var}"] = 100 * np.exp(np.cumsum(g))
            else:                                                  # rate in percent
                base = rng.uniform(3, 6)
                cols[f"{reg}_{var}"] = base + 0.8 * driver
    return pd.DataFrame(cols, index=labels), pd.Series(m, index=labels, name="macro_factor")


def transform_macro(levels):
    """yoy, 4-quarter moving average of yoy, and lags. Growth series use percent change."""
    out = {}
    for col in levels.columns:
        var = col.split("_", 1)[1]
        kind = VARIABLES[var][1]
        s = levels[col]
        yoy = (s.pct_change(4) * 100) if kind == "growth" else s.diff(4)
        ma = yoy.rolling(4).mean()
        out[f"MEV_{col}_yoy"] = yoy
        out[f"MEV_{col}_yoy_4QMA"] = ma
        out[f"MEV_{col}_yoy_lag_1"] = yoy.shift(1)
        out[f"MEV_{col}_yoy_4QMA_lag_2"] = ma.shift(2)
    return pd.DataFrame(out)


def simulate_panel(seed=2026, n_obligors=200, first_quarter=201503, n_quarters=40, burn_in=8):
    """
    Returns dict with
      long      long-format responses (obligor_id, question, year, max_yyyyqq,
                lagged_response, max_response)
      mevs      quarter x MEV DataFrame (index max_yyyyqq)
      truth     dict of true parameters, true Z and true common factor
    """
    rng = np.random.default_rng(seed)
    levels, macro = simulate_macro(rng)
    mev_all = transform_macro(levels).dropna()
    quarters = quarter_labels(first_quarter // 100, n_quarters)
    pre = [q for q in mev_all.index if q < first_quarter][-burn_in:]
    sim_q = pre + quarters
    mev = mev_all.loc[sim_q]
    est = mev.loc[quarters]
    mu, sd = est.mean(), est.std()                           # model standardises on its sample
    Xstd = (mev - mu) / sd

    w = rng.normal(0, 0.6, n_obligors)                       # obligor frailty, shared by questions
    c = rng.normal(0, 1, len(sim_q))                         # common factor, iid N(0,1)
    rows, z_true = [], {}
    for q, spec in TRUTH.items():
        K, C = spec["K"], true_thresholds(spec["K"])
        gam = np.array([g for _, g in spec["mevs"]])
        cols = [m for m, _ in spec["mevs"]]
        e = rng.normal(0, 1, len(sim_q))
        z = Xstd[cols].values @ gam + spec["a"] * c + spec["b"] * e
        z_true[q] = pd.Series(z, index=sim_q)
        # initial state from the unconditional row mix, tilted by frailty
        marg = P0[K].mean(axis=0)
        state = np.array([rng.choice(K, p=_tilt(marg, wi)) for wi in w]) + 1
        for t_i, qtr in enumerate(sim_q):
            Cf = np.c_[np.full(K, -np.inf), C, np.full(K, np.inf)]
            new = state.copy()
            for i in range(n_obligors):
                F = expit(Cf[state[i] - 1] - (z[t_i] + 0.8 * w[i]))
                p = np.diff(F)
                new[i] = rng.choice(K, p=p / p.sum()) + 1
            if qtr >= first_quarter:
                rows.append(pd.DataFrame({
                    "obligor_id": np.arange(1, n_obligors + 1), "question": q,
                    "year": qtr // 100, "max_yyyyqq": qtr,
                    "lagged_response": state, "max_response": new}))
            state = new
    long = pd.concat(rows, ignore_index=True)
    truth = {"spec": TRUTH, "z": pd.DataFrame(z_true).loc[quarters],
             "common_factor": pd.Series(c, index=sim_q).loc[quarters],
             "macro_factor": macro.loc[quarters], "mev_mean": mu, "mev_sd": sd,
             "thresholds": {q: true_thresholds(s["K"]) for q, s in TRUTH.items()},
             "frailty": w}
    mevs = est.copy()
    mevs.index.name = "max_yyyyqq"
    return {"long": long, "mevs": mevs, "truth": truth}


def _tilt(p, w):
    """Shift an initial category mix towards worse states for high frailty."""
    K = len(p)
    q = p * np.exp(0.9 * w * np.arange(K))
    return q / q.sum()


# ----------------------------------------------------------------------------
# Flexible generator for the robustness experiments (vectorised, new random stream)
# ----------------------------------------------------------------------------
def scaled_thresholds(K, migration_scale=1.0):
    """Thresholds when the off-diagonal migration probabilities are multiplied by migration_scale."""
    P = P0[K].copy()
    off = P - np.diag(np.diag(P))
    off = off * migration_scale
    P = off + np.diag(1.0 - off.sum(axis=1))
    return logit(np.cumsum(P, axis=1)[:, :K - 1])


def _unit_shocks(rng, n, kind):
    """Unit-variance shocks: normal or Student t with 4 degrees of freedom."""
    if kind == "t4":
        return rng.standard_t(4, n) / np.sqrt(2.0)
    return rng.normal(0, 1, n)


def simulate_panel_flex(seed=2026, n_obligors=200, n_train=28, n_test=12, migration_scale=1.0,
                        common="iid", rho=0.7, mev_effect="linear", dependence="one_factor",
                        a_scale=1.0, b_scale=1.0, shock="normal", frailty_load=0.8, burn_in=8):
    """
    Same design as simulate_panel with switches for the experiments.

    common      "iid" (the model's assumption) or "ar1" (persistent common factor, coefficient rho)
    mev_effect  "linear" or "tail" (h(x) = x + 0.35 x |x|, so large moves count more)
    dependence  "one_factor" or "two_group" (Q1-Q4 and Q5-Q8 load on separate, independent factors)
    a_scale     multiplies every common-factor loading (0 removes question dependence)
    b_scale     multiplies every idiosyncratic sd
    shock       "normal" or "t4" for c and e
    """
    rng = np.random.default_rng(seed)
    T = n_train + n_test
    n_macro = 16 + T
    test_start = 16 + n_train
    episodes = [(test_start + 1.5, 3.0, 2.2), (test_start - 13.5, 3.0, 1.8)]
    for k in (1, 2):
        c0 = test_start - 13.5 - 16 * k
        if c0 > 3:
            episodes.append((c0, 3.0, 1.6))
    levels, macro = simulate_macro(rng, 2011, n_macro, episodes=episodes)
    mev_all = transform_macro(levels).dropna()
    first_quarter = 201503
    quarters = quarter_labels(2015, T)
    pre = [q for q in mev_all.index if q < first_quarter][-burn_in:]
    sim_q = pre + quarters
    mev = mev_all.loc[sim_q]
    est = mev.loc[quarters]
    mu, sd = est.mean(), est.std()
    Xstd = (mev - mu) / sd
    n = len(sim_q)

    w = rng.normal(0, 0.6, n_obligors)
    def factor():
        eps = _unit_shocks(rng, n, shock)
        if common != "ar1":
            return eps
        c = np.zeros(n)
        c[0] = eps[0]
        for t in range(1, n):
            c[t] = rho * c[t - 1] + np.sqrt(1 - rho ** 2) * eps[t]
        return c
    c1 = factor()
    c2 = factor() if dependence == "two_group" else None
    rows, z_true = [], {}
    for q, spec in TRUTH.items():
        K = spec["K"]
        C = scaled_thresholds(K, migration_scale)
        gam = np.array([g for _, g in spec["mevs"]])
        cols = [m for m, _ in spec["mevs"]]
        X = Xstd[cols].values
        if mev_effect == "tail":
            X = X + 0.35 * X * np.abs(X)
        cq = c2 if (c2 is not None and int(q[1:]) > 4) else c1
        e = _unit_shocks(rng, n, shock)
        z = X @ gam + a_scale * spec["a"] * cq + b_scale * spec["b"] * e
        z_true[q] = pd.Series(z, index=sim_q)
        marg = P0[K].mean(axis=0)
        probs = np.array([_tilt(marg, wi) for wi in w])
        state = (probs.cumsum(axis=1) < rng.random(n_obligors)[:, None]).sum(axis=1) + 1
        Cf = np.c_[np.full(K, -np.inf), C, np.full(K, np.inf)]
        for t_i, qtr in enumerate(sim_q):
            F = expit(Cf[state - 1] - (z[t_i] + frailty_load * w)[:, None])
            new = (rng.random(n_obligors)[:, None] > F[:, 1:K]).sum(axis=1) + 1
            if qtr >= first_quarter:
                rows.append(pd.DataFrame({"obligor_id": np.arange(1, n_obligors + 1), "question": q,
                                          "year": qtr // 100, "max_yyyyqq": qtr,
                                          "lagged_response": state, "max_response": new}))
            state = new
    long = pd.concat(rows, ignore_index=True)
    truth = {"spec": TRUTH, "z": pd.DataFrame(z_true).loc[quarters],
             "common_factor": pd.Series(c1, index=sim_q).loc[quarters],
             "common_factor2": None if c2 is None else pd.Series(c2, index=sim_q).loc[quarters],
             "mev_mean": mu, "mev_sd": sd}
    mevs = est.copy(); mevs.index.name = "max_yyyyqq"
    return {"long": long, "mevs": mevs, "truth": truth}
