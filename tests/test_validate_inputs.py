from validation.validate_inputs_pydantic import Config
import pytest

def test_valid_config():
    cfg = Config(input_path="data.csv", report_year=2022)
    assert cfg.report_year == 2022

def test_invalid_year():
    with pytest.raises(ValueError):
        Config(input_path="data.csv", report_year=1990)


@pytest.mark.parametrize("year, ok", [(1999, False), (2000, True), (2030, True), (2031, False)])
def test_year_bounds_are_inclusive(year, ok):
    if ok:
        assert Config(input_path="data.csv", report_year=year).report_year == year
    else:
        with pytest.raises(ValueError, match="Invalid reporting year"):
            Config(input_path="data.csv", report_year=year)
