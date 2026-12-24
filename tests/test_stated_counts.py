"""The number of tests is written in the README, landing page and notes."""
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

WHOLE_SUITE = {
    "README.md": r"pytest tests/\s+# (\d+) tests",
    "index.html": r"<b>(\d+)</b><span>Tests</span>",
    "CLAUDE.md": r"Sizes, so nobody has to guess again: (\d+) tests",
    "requirements.txt": r"full test suite\s+(?:# )?green \((\d+) tests\)",
}
INEQUALITY = {
    "README.md": r"All survey-weighted\. (\d+) tests",
    "index.html": r'class="note">(\d+) tests, each checking an identity',
    "inequality/README.md": r"`tests/test_inequality\.py`, (\d+) checks",
}


def _stated(path, pattern):
    found = re.findall(pattern, (ROOT / path).read_text(encoding="utf-8"))
    assert len(found) == 1, f"{path}: expected one match for {pattern!r}, found {found}"
    return int(found[0])


def test_stated_counts_match_the_suite(request):
    files = [Path(str(item.fspath)).name for item in request.session.items]
    if set(files) != {p.name for p in (ROOT / "tests").glob("test_*.py")}:
        pytest.skip("needs the whole suite: run pytest tests/")
    assert {p: _stated(p, r) for p, r in WHOLE_SUITE.items()} == dict.fromkeys(
        WHOLE_SUITE, len(files))
    assert {p: _stated(p, r) for p, r in INEQUALITY.items()} == dict.fromkeys(
        INEQUALITY, files.count("test_inequality.py"))
