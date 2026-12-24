import pandas as pd
import pytest

from cleaning.data_cleaning_pipeline import CleaningPipeline


@pytest.fixture
def raw():
    # Missing shares: name 0, x 0, half 0.5, mostly 0.75.
    return pd.DataFrame({
        "name": ["a", "b", "c", "d"],
        "x": [1.0, 2.0, 3.0, 90.0],
        "half": [1.0, None, 3.0, None],
        "mostly": [1.0, None, None, None],
    })


@pytest.mark.parametrize("threshold, kept", [
    (0.8, ["name", "x", "half", "mostly"]),
    (0.5, ["name", "x", "half"]),
    (0.3, ["name", "x"]),
])
def test_drop_compares_the_missing_share(raw, threshold, kept):
    out = CleaningPipeline(raw).handle_missing("drop", threshold=threshold).get_result()
    assert list(out.columns) == kept


def test_flag_outliers_skips_text_and_boolean_columns(raw):
    # On pandas 3 a text column has its own type, and testing it with numpy raised.
    raw["yes"] = [True, False, True, False]
    for text in ("object", "string"):
        raw["name"] = raw["name"].astype(text)
        out = CleaningPipeline(raw).flag_outliers(["name", "yes", "x", "absent"]).get_result()
        assert out["x_outlier"].tolist() == [False, False, False, True]
        assert "name_outlier" not in out and "yes_outlier" not in out


def test_the_input_frame_is_left_alone(raw):
    before = raw.copy()
    CleaningPipeline(raw).handle_missing("median").flag_outliers(["x"]).get_result()
    pd.testing.assert_frame_equal(raw, before)
