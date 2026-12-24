import pandas as pd


def test_generate_profile_writes_a_report_and_calls_nobody(tmp_path, monkeypatch):
    # Imported here so that a broken profiling install fails this test alone.
    from eda.profile_data_quick import generate_profile

    import requests

    calls = []
    monkeypatch.setattr(requests, "get", lambda url, *a, **k: calls.append(url))
    out = tmp_path / "report.html"
    generate_profile(pd.DataFrame({"age": range(50), "sex": list("fm") * 25}), out)
    assert "Data Profile Report" in out.read_text(encoding="utf-8")
    assert calls == []
