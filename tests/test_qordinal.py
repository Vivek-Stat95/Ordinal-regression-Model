import numpy as np, pandas as pd, pytest
from qordinal.ordinal_mev_model import trans_probs, thresholds, base_name, prepare_data, fit
from qordinal.signs import expected_sign, expected_sign_dict
from qordinal.simulate import simulate_panel, true_thresholds, quarter_labels
from qordinal.allocate_responses import allocate_responses, default_risk_score
from qordinal import (load_model, save_model, scenario_matrices, predict_responses)
from qordinal.multi_question_model import joint_fit, per_question_selection, assign_diverse


def test_rows_sum_to_one():
    P = trans_probs(true_thresholds(4), np.array([-1.0, 0.0, 2.0]))
    assert P.shape == (3, 4, 4)
    assert np.allclose(P.sum(axis=-1), 1.0) and (P >= 0).all()


def test_stress_moves_mass_to_worse_responses():
    C = true_thresholds(4)
    lo, hi = trans_probs(C, np.array([-1.0]))[0], trans_probs(C, np.array([1.0]))[0]
    mean = lambda P: P @ np.arange(1, 5)
    assert (mean(hi) > mean(lo)).all()


def test_thresholds_increase_within_rows():
    theta = np.random.default_rng(0).normal(size=12)
    C = thresholds(theta, "row", 4)
    assert (np.diff(C, axis=1) > 0).all()


def test_same_series_rule():
    assert base_name("MEV_GB_Government debt_yoy_4QMA_lag_2") == base_name("MEV_GB_Government debt_yoy")


def test_sign_rules():
    assert expected_sign("MEV_GB_Unemployment_yoy") == 1
    assert expected_sign("MEV_US_GDP_yoy_lag_1") == -1
    assert expected_sign("MEV_US_Mystery_yoy") == 0


def test_quarter_labels():
    assert quarter_labels(2015, 5) == [201503, 201506, 201509, 201512, 201603]


@pytest.fixture(scope="module")
def small_panel():
    d = simulate_panel(seed=7, n_obligors=60)
    d["long"] = d["long"][d["long"]["question"].isin(["Q3", "Q6"])]
    df = d["long"].merge(d["mevs"].reset_index(), on="max_yyyyqq")
    return d, df


def test_simulated_panel_shape(small_panel):
    d, df = small_panel
    assert d["mevs"].shape == (40, 132) and df["max_yyyyqq"].nunique() == 40
    assert set(df["max_response"]) <= {1, 2, 3, 4}


def test_joint_fit_save_load_and_allocation(small_panel, tmp_path):
    d, df = small_panel
    truth_cols = ["MEV_EU_Unemployment_yoy", "MEV_EU_GDP_yoy", "MEV_GB_Unemployment_yoy", "MEV_US_GDP_yoy"]
    sd = expected_sign_dict(truth_cols)
    sel = per_question_selection(df, truth_cols, sizes=(1,), top_screen=4, expected_sign=sd)
    asg = pd.DataFrame({"mevs": [("MEV_EU_Unemployment_yoy",), ("MEV_EU_GDP_yoy",)]}, index=["Q3", "Q6"])
    asg.index.name = "question"
    jf = joint_fit(df, sel, asg, expected_sign=sd)
    assert jf["converged"]
    g = {b["q"]: b["gamma"][0] for b in jf["blocks"]}
    assert g["Q3"] > 0 and g["Q6"] < 0                      # signs follow the economics
    path = str(tmp_path / "m.json"); save_model(jf, path)
    jl = load_model(path)
    scen = d["mevs"].iloc[[0, 10, 20]][["MEV_EU_Unemployment_yoy", "MEV_EU_GDP_yoy"]]
    A, B = scenario_matrices(jf, scen), scenario_matrices(jl, scen)
    assert max(np.abs(A[q] - B[q]).max() for q in A) < 1e-10
    cur = df[df["max_yyyyqq"] == 202412][["obligor_id", "question", "max_response"]].rename(
        columns={"max_response": "current_rating"})
    mild, harsh = scen.iloc[[0]].copy(), scen.iloc[[0]].copy()
    harsh["MEV_EU_Unemployment_yoy"] += 5 * d["mevs"]["MEV_EU_Unemployment_yoy"].std()
    harsh["MEV_EU_GDP_yoy"] -= 5 * d["mevs"]["MEV_EU_GDP_yoy"].std()
    risk = default_risk_score(cur)
    a1 = allocate_responses(predict_responses(jl, mild, cur), risk)
    a2 = allocate_responses(predict_responses(jl, harsh, cur), risk)
    assert (a2["allocated_response"].values >= a1["allocated_response"].values).all()


def test_scorecard_chain():
    from qordinal.scorecard import weighted_score, score_to_pd, pd_to_grade, grade_obligors
    r = pd.DataFrame({"obligor_id": [1, 1, 2, 2], "question": ["A", "B", "A", "B"], "response": [1, 1, 4, 4]})
    s = weighted_score(r, {"A": 2, "B": 2})                  # weights are normalised
    assert np.allclose(s.values, [1.0, 4.0])
    p = score_to_pd(s.values)
    assert p[0] < p[1]
    g = grade_obligors(r, {"A": 0.5, "B": 0.5})
    assert g.loc[1, "grade"] < g.loc[2, "grade"]
    assert (np.diff(pd_to_grade(np.linspace(0.0005, 0.9, 50))) >= 0).all()


def test_flex_simulator_switches():
    from qordinal.simulate import simulate_panel_flex
    base = simulate_panel_flex(seed=3, n_obligors=40)
    low = simulate_panel_flex(seed=3, n_obligors=40, migration_scale=0.3)
    rate = lambda d: (d["long"]["max_response"] != d["long"]["lagged_response"]).mean()
    assert rate(low) < rate(base)                                   # fewer migrations
    longer = simulate_panel_flex(seed=3, n_obligors=20, n_train=40)
    assert longer["long"]["max_yyyyqq"].nunique() == 52 and longer["mevs"].shape[0] == 52
    nodep = simulate_panel_flex(seed=3, n_obligors=20, a_scale=0.0, dependence="two_group", common="ar1", shock="t4")
    assert nodep["truth"]["common_factor2"] is not None
