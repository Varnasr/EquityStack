# Cleaning

- `clean_column_names.py`: snake_case column names.
- `convert_dtypes.py`: type conversion that reports a failure and carries on.
- `handle_missing_values.py`: drop, fill or flag missing values.
- `data_cleaning_pipeline.py`: `CleaningPipeline` does these in sequence, flags
  outliers by the interquartile range and keeps a log of every step.

Tools: `pandas`, `numpy`
