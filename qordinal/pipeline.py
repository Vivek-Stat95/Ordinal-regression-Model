"""End-to-end helper: selection -> diversity assignment -> repaired joint fit."""
import pandas as pd

from .multi_question_model import per_question_selection, fit_with_repair
from .signs import expected_sign_dict

META = ["obligor_id", "question", "year", "max_yyyyqq", "max_response", "lagged_response"]


def load_panel(long_csv, mev_csv):
    """Merge the long response panel with the quarter-level MEV table."""
    long = pd.read_csv(long_csv)
    mevs = pd.read_csv(mev_csv)
    return long.merge(mevs, on="max_yyyyqq", how="left"), mevs


def mev_columns(mevs):
    return [c for c in mevs.columns if c != "max_yyyyqq"]


def fit_pipeline(df, cands, sign_dict=None, top_screen=20, sizes=(1, 2), K_map=None,
                 train_end=None):
    """Run all steps on df (optionally truncated at train_end, a yyyyqq integer)."""
    if train_end is not None:
        df = df[df["max_yyyyqq"] <= train_end]
    sign_dict = sign_dict or expected_sign_dict(cands)
    sel = per_question_selection(df, cands, sizes=sizes, top_screen=top_screen,
                                 expected_sign=sign_dict, K_map=K_map)
    jf, asg, log = fit_with_repair(df, sel, expected_sign=sign_dict)
    return {"df": df, "sel": sel, "jf": jf, "assignment": asg, "repair_log": log,
            "sign_dict": sign_dict}
