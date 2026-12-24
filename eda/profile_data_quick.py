# Quick EDA report using ydata-profiling.
#
# This was pandas-profiling, which the maintainers renamed to ydata-profiling at
# version 4. The import path changed with it: pandas_profiling no longer exists,
# and the old package fails to install on Python 3.11 because its htmlmin
# dependency cannot build a wheel.
#
# It still imports pkg_resources, which setuptools 81 removed, so
# requirements.txt pins an earlier setuptools.
#
# The package reports the size of every table it profiles to its maker over the
# network. Survey work should not do that unasked, so it is switched off here.
# Set the variable to an empty string before importing to allow it.
import os

os.environ.setdefault("YDATA_PROFILING_NO_ANALYTICS", "1")

from ydata_profiling import ProfileReport

def generate_profile(df, path="profile_report.html"):
    profile = ProfileReport(df, title="Data Profile Report", explorative=True)
    profile.to_file(path)
