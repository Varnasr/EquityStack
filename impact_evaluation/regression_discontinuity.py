"""
Regression Discontinuity Design for sharp cutoff-based evaluation.
"""

import statsmodels.formula.api as smf
from scipy.stats import binomtest


def sharp_rdd(df, outcome, running_var, cutoff=0.0, bandwidth=None):
    """
    Estimate the jump at the cutoff using local linear regression.

    The coefficient on `_above` is the outcome just above the cutoff minus the
    outcome just below it. If the programme goes to units below the cutoff, as
    with a poverty score, the effect of the programme is that coefficient with
    its sign reversed.

    The standard errors are ordinary least squares, and observations inside the
    bandwidth are weighted equally.

    Parameters
    ----------
    bandwidth : float, optional - restrict to observations within bandwidth of cutoff
    """
    df = df.copy()
    if bandwidth is not None:
        df = df[abs(df[running_var] - cutoff) <= bandwidth]

    df["_above"] = (df[running_var] >= cutoff).astype(int)
    df["_centered"] = df[running_var] - cutoff
    model = smf.ols(f"{outcome} ~ _above + _centered + _above:_centered", data=df).fit()
    return model


def rule_of_thumb_bandwidth(df, running_var, cutoff=0.0):
    """
    Normal-reference bandwidth, 1.06 * sd * n ** (-1/5).

    This is a starting point for a sensitivity table, chosen from the spread of
    the running variable alone. It does not look at the outcome, so it is not
    the Imbens-Kalyanaraman or any other mean-squared-error optimal bandwidth.
    Report the estimate at half and at twice this value as well.
    """
    centered = df[running_var] - cutoff
    h = 1.06 * centered.std() * len(centered) ** (-0.2)
    return round(h, 2)


# Until December 2026 this function claimed the Imbens-Kalyanaraman method,
# which it never computed. The old name is kept so that existing code runs.
optimal_bandwidth_ik = rule_of_thumb_bandwidth


def density_test(df, running_var, cutoff=0.0, bandwidth=None):
    """
    Compare the number of units just below and just above the cutoff.

    With a `bandwidth`, only units within it are counted and `p_value` is the
    exact two-sided binomial probability of a split at least this uneven when a
    unit is equally likely to fall on either side. That holds when the window is
    narrow enough for the density of the running variable to be flat inside it.
    `manipulation_concern` is then `p_value < 0.05`.

    Without a bandwidth the counts cover the whole sample, `p_value` is None and
    `manipulation_concern` only says that the two sides differ in size by more
    than 30 per cent. A cutoff away from the median does that by itself, so pass
    a bandwidth before drawing a conclusion.

    This is a check on counts. It is not the McCrary (2008) test, which compares
    estimates of the density on each side.
    """
    x = df[running_var].dropna()
    if bandwidth is not None:
        if bandwidth <= 0:
            raise ValueError("density_test: bandwidth must be positive")
        x = x[(x - cutoff).abs() <= bandwidth]
    below = int((x < cutoff).sum())
    above = int((x >= cutoff).sum())
    ratio = below / max(above, 1)
    p_value = None
    concern = abs(ratio - 1) > 0.3
    if bandwidth is not None:
        if below + above == 0:
            raise ValueError("density_test: no observations within the bandwidth")
        p_value = float(binomtest(below, below + above, 0.5).pvalue)
        concern = p_value < 0.05
    return {
        "n_below": below,
        "n_above": above,
        "ratio": round(ratio, 2),
        "p_value": p_value,
        "manipulation_concern": concern,
    }
