# Third party imports
import pandas as pd

# First party imports
from toolbox_utils import tsutils


def test_int_returns():
    a = tsutils.common_kwds(1)
    assert a.iloc[0, 0] == 1


def test_float_returns():
    a = tsutils.common_kwds(1.1)
    assert a.iloc[0, 0] == 1.1


def test_read_csv_returns_api():
    a = tsutils.common_kwds(input_tsd=["tests/data_period.daily.csv", 1])
    ref = pd.read_csv("tests/data_period.daily.csv", index_col=0, parse_dates=True)
    pd.testing.assert_frame_equal(a, ref, check_freq=False, check_dtype=False)


def test_read_csv_returns_cli():
    a = tsutils.common_kwds(input_tsd="tests/data_period.daily.csv,1")
    ref = pd.read_csv("tests/data_period.daily.csv", index_col=0, parse_dates=True)
    pd.testing.assert_frame_equal(a, ref, check_freq=False, check_dtype=False)
