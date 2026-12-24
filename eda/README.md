# Exploratory data analysis

`profile_data_quick.py` writes an HTML profile of a table in one call:

```python
from eda.profile_data_quick import generate_profile
generate_profile(df, "report.html")
```

The report prints sample rows and the most frequent values of every column. With
survey microdata, treat it as confidential, like the data it describes.

By default `ydata-profiling` reports the size of each table to its maker. This
module switches that off.
