# Tests

```
pip install -r requirements.txt
pip install pytest
PYTHONPATH=$(pwd) pytest tests/
```

The tests for `inequality/`, `survey_estimation/` and `impact_evaluation/` compare
results with answers known without the code: closed forms, identities and values
worked out by hand. The rest check that each helper does what it says on a small
table. No external data is needed.

`test_stated_counts.py` compares the number of tests written in the documents
with the number pytest collected.
