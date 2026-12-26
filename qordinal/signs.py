"""Expected-sign rules: +1 means a higher MEV value signals more obligor stress."""
import re

# keyword -> sign. The first matching keyword wins, so list specific names first.
SIGN_KEYWORDS = [
    ("unemployment", +1), ("government debt", +1), ("cpi", +1), ("inflation", +1),
    ("policy rate", +1), ("oil", +1),
    ("gdp", -1), ("real income", -1), ("retail", -1), ("export", -1),
    ("equity", -1), ("house price", -1),
]


def expected_sign(mev, keywords=SIGN_KEYWORDS):
    """Return +1/-1 for one MEV name, or 0 if no keyword matches (no sign constraint)."""
    name = str(mev).lower()
    for key, s in keywords:
        if re.search(re.escape(key), name):
            return s
    return 0


def expected_sign_dict(mev_names, keywords=SIGN_KEYWORDS):
    """Build the {mev: sign} dictionary used by the selection and joint-fit routines."""
    return {m: expected_sign(m, keywords) for m in mev_names}
