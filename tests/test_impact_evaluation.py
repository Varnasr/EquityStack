"""Checks against answers known without the code: means, exact lines, binomials."""
import numpy as np
import pandas as pd
import pytest

from impact_evaluation.difference_in_differences import estimate_did, event_study
from impact_evaluation.propensity_score_matching import (
    balance_table, estimate_att, nearest_neighbor_match)
from impact_evaluation.regression_discontinuity import (
    density_test, optimal_bandwidth_ik, rule_of_thumb_bandwidth, sharp_rdd)


def test_did_is_the_difference_of_four_means():
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"t": np.repeat([0, 1], 40), "post": np.tile([0, 1], 40)})
    df["y"] = 3 + 2 * df.t + df.post + 1.5 * df.t * df.post + rng.normal(size=80)
    m = df.groupby(["t", "post"]).y.mean()
    by_hand = (m[1, 1] - m[1, 0]) - (m[0, 1] - m[0, 0])
    assert estimate_did(df, "y", "t", "post").params["_treat_post"] == pytest.approx(by_hand)
    es = event_study(df, "y", "t", "post", ref_period=0).set_index("period")
    assert es.loc[1, "estimate"] == pytest.approx(by_hand, abs=5e-4)
    assert es.loc[0, "estimate"] == 0


def test_rdd_recovers_an_exact_jump_and_its_sign():
    x = np.linspace(-1, 1, 41)
    df = pd.DataFrame({"x": x, "y": 1 + 2 * x + np.where(x >= 0, 0.7 - 0.5 * x, 0)})
    assert sharp_rdd(df, "y", "x").params["_above"] == pytest.approx(0.7)
    # Treated below the cutoff: the coefficient has the opposite sign to the effect.
    df["y"] = 1 + 2 * x + np.where(x < 0, 0.7, 0)
    assert sharp_rdd(df, "y", "x", bandwidth=0.5).params["_above"] == pytest.approx(-0.7)


def test_rule_of_thumb_bandwidth():
    df = pd.DataFrame({"x": [-1.0, 1.0] * 16})
    # sd = sqrt(32/31), n ** (-1/5) = 1/2
    assert rule_of_thumb_bandwidth(df, "x") == round(1.06 * np.sqrt(32 / 31) / 2, 2)
    assert optimal_bandwidth_ik is rule_of_thumb_bandwidth


def test_density_test_is_an_exact_binomial_inside_the_window():
    x = [-0.1] * 8 + [0.1] * 2 + [5.0] * 100
    got = density_test(pd.DataFrame({"x": x}), "x", bandwidth=1)
    assert (got["n_below"], got["n_above"]) == (8, 2)
    # Two-sided: 2 * (C(10,0) + C(10,1) + C(10,2)) / 2**10
    assert got["p_value"] == pytest.approx(112 / 1024)
    assert not got["manipulation_concern"]
    x = [-0.1] * 10 + [5.0] * 10
    got = density_test(pd.DataFrame({"x": x}), "x", bandwidth=1)
    assert got["p_value"] == pytest.approx(2 / 1024)
    assert got["manipulation_concern"]


def test_density_test_without_a_window_gives_counts_and_no_p_value():
    got = density_test(pd.DataFrame({"x": [-1, -1, 1, np.nan]}), "x")
    assert got == {"n_below": 2, "n_above": 1, "ratio": 2.0,
                   "p_value": None, "manipulation_concern": True}
    with pytest.raises(ValueError):
        density_test(pd.DataFrame({"x": [3.0]}), "x", bandwidth=1)


def test_matching_by_hand():
    df = pd.DataFrame({
        "t": [1, 1, 1, 0, 0, 0],
        "pscore": [0.50, 0.30, 0.90, 0.52, 0.31, 0.10],
        "y": [10.0, 7.0, 99.0, 6.0, 5.0, 0.0],
    })
    m = nearest_neighbor_match(df, "t", caliper=0.1)
    assert m[["treated_idx", "control_idx"]].values.tolist() == [[0, 3], [1, 4]]
    # Differences 4 and 2: mean 3, sample sd sqrt(2), se sqrt(2)/sqrt(2) = 1
    assert estimate_att(df, "y", m) == {"att": 3.0, "se": 1.0, "n_pairs": 2}
    # Matched y: treated 10 and 7, control 6 and 5. Difference 3, pooled sd sqrt(2.5)
    row = balance_table(df, "t", ["y"], m).iloc[0]
    assert row["smd_after"] == round(3 / np.sqrt(2.5), 3)


def test_no_match_within_the_caliper_is_refused():
    df = pd.DataFrame({"t": [1, 0], "pscore": [0.9, 0.1], "y": [1.0, 0.0]})
    m = nearest_neighbor_match(df, "t")
    assert len(m) == 0
    with pytest.raises(ValueError):
        estimate_att(df, "y", m)
