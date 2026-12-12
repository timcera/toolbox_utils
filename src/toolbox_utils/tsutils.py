"""A collection of functions used by toolbox_utils, wdmtoolbox, ...etc."""

# Standard library imports
import bz2
import datetime
import gzip
import inspect
import os
import platform
import re
import sys
from ast import literal_eval
from collections import OrderedDict
from collections.abc import Callable
from contextlib import suppress
from functools import reduce, wraps
from importlib.metadata import distribution
from io import BytesIO, StringIO, TextIOWrapper
from pathlib import Path
from string import Template
from textwrap import TextWrapper, dedent
from typing import Any, Literal
from urllib.parse import urlparse

# Third party imports
import dateparser
import numpy as np
import pandas as pd
import pint_pandas  # not used directly, but required to use pint in pandas
from numpy import int64, ndarray
from pandas.core.frame import DataFrame
from pandas.core.indexes.base import Index
from pandas.tseries.frequencies import to_offset
from pydantic import validate_call
from scipy.stats.distributions import lognorm, norm
from tabulate import simple_separated_format
from tabulate import tabulate as tb

# Local folder imports
from .readers.hbn import hbn_extract as hbn
from .readers.hdf5 import hdf5_extract as hdf5
from .readers.plotgen import plotgen_extract as plotgen
from .readers.wdm import wdm_extract as wdm
from .utils import pandas_offset_by_version

# This is here so that linters don't remove the pint_pandas import which is
# needed to use pint in pandas
_ = pint_pandas.version("pint")

# Constants for read_iso_ts and common_kwds functions
NA_VALUE_SPACES_RANGE = range(1, 21)  # 1 to 20 spaces for padding variations
DEFAULT_INDEX_COL = 0  # First column is used as index
MULTI_SOURCE_RENAME_SUFFIX = "_r"  # Suffix for multi-source column name conflicts


def normalize_command_line_args(args: list) -> list:
    """
    Normalize command line arguments.

    Parameters
    ----------
    args
        The command line arguments.

    Returns
    -------
    normalize_command_line_args
        The normalized command line arguments.
    """
    nargs = ",".join(args)
    nargs = nargs.split(",")

    rargs = []

    for arg in nargs:
        if os.path.exists(arg):
            rargs.append([arg])
        else:
            rargs[-1].append(arg)

    return rargs


def error_wrapper(estr: str) -> str:
    """
    Wrap estr into error format used by toolboxes.

    Parameters
    ----------
    estr
        The error message to wrap.

    Returns
    -------
    error_wrapper
        The wrapped error message.
    """
    wrapper = TextWrapper(initial_indent="*   ", subsequent_indent="*   ")

    estr = dedent(estr)

    nestr = ["", "*"]

    for paragraph in estr.split("\n\n"):
        nestr.extend(("\n".join(wrapper.wrap(paragraph.strip())), "*"))
    nestr.append("")

    return "\n".join(nestr)


_CODES = {
    "SUB_D": {
        "ns": "nanoseconds",
        "us": "microseconds",
        "ms": "milliseconds",
        "s": "secondly",
        "min": "minutely",
        "h": "hourly",
    },
    "DAILY": {
        "D": "calendar Day",
        "B": "Business Day",
        "C": "Custom Business Day (experimental)",
    },
    "WEEKLY": {
        "W": "Weekly",
        "W-SUN": "Weekly frequency (SUNdays)",
        "W-MON": "Weekly frequency (MONdays)",
        "W-TUE": "Weekly frequency (TUEsdays)",
        "W-WED": "Weekly frequency (WEDnesdays)",
        "W-THU": "Weekly frequency (THUrsdays)",
        "W-FRI": "Weekly frequency (FRIdays)",
        "W-SAT": "Weekly frequency (SATurdays)",
    },
    "MONTH": {
        "ME": "Month end",
        "MS": "Month Start",
        "BME": "Business Month end",
        "BMS": "Business Month Start",
        "CBME": "Custom Business Month end",
        "CBMS": "Custom Business Month Start",
    },
    "QUARTERLY": {
        "QE": "Quarter end",
        "QE-JAN": "Quarterly, quarter ends end of JANuary",
        "QE-FEB": "Quarterly, quarter ends end of FEBruary",
        "QE-MAR": "Quarterly, quarter ends end of MARch",
        "QE-APR": "Quarterly, quarter ends end of APRil",
        "QE-MAY": "Quarterly, quarter ends end of MAY",
        "QE-JUN": "Quarterly, quarter ends end of JUNe",
        "QE-JUL": "Quarterly, quarter ends end of JULy",
        "QE-AUG": "Quarterly, quarter ends end of AUGust",
        "QE-SEP": "Quarterly, quarter ends end of SEPtember",
        "QE-OCT": "Quarterly, quarter ends end of OCTober",
        "QE-NOV": "Quarterly, quarter ends end of NOVember",
        "QE-DEC": "Quarterly, quarter ends end of DECember",
        "QS": "Quarter Start",
        "QS-JAN": "Quarterly, quarter Starts end of JANuary",
        "QS-FEB": "Quarterly, quarter Starts end of FEBruary",
        "QS-MAR": "Quarterly, quarter Starts end of MARch",
        "QS-APR": "Quarterly, quarter Starts end of APRil",
        "QS-MAY": "Quarterly, quarter Starts end of MAY",
        "QS-JUN": "Quarterly, quarter Starts end of JUNe",
        "QS-JUL": "Quarterly, quarter Starts end of JULy",
        "QS-AUG": "Quarterly, quarter Starts end of AUGust",
        "QS-SEP": "Quarterly, quarter Starts end of SEPtember",
        "QS-OCT": "Quarterly, quarter Starts end of OCTober",
        "QS-NOV": "Quarterly, quarter Starts end of NOVember",
        "QS-DEC": "Quarterly, quarter Starts end of DECember",
        "BQE": "Business Quarter end",
        "BQS": "Business Quarter Start",
    },
    "ANNUAL": {
        "YE": "Annual end",
        "YE-JAN": "Annual, year ends end of JANuary",
        "YE-FEB": "Annual, year ends end of FEBruary",
        "YE-MAR": "Annual, year ends end of MARch",
        "YE-APR": "Annual, year ends end of APRil",
        "YE-MAY": "Annual, year ends end of MAY",
        "YE-JUN": "Annual, year ends end of JUNe",
        "YE-JUL": "Annual, year ends end of JULy",
        "YE-AUG": "Annual, year ends end of AUGust",
        "YE-SEP": "Annual, year ends end of SEPtember",
        "YE-OCT": "Annual, year ends end of OCTober",
        "YE-NOV": "Annual, year ends end of NOVember",
        "YE-DEC": "Annual, year ends end of DECember",
        "YS": "Annual Start",
        "YS-JAN": "Annual, year Starts end of JANuary",
        "YS-FEB": "Annual, year Starts end of FEBruary",
        "YS-MAR": "Annual, year Starts end of MARch",
        "YS-APR": "Annual, year Starts end of APRil",
        "YS-MAY": "Annual, year Starts end of MAY",
        "YS-JUN": "Annual, year Starts end of JUNe",
        "YS-JUL": "Annual, year Starts end of JULy",
        "YS-AUG": "Annual, year Starts end of AUGust",
        "YS-SEP": "Annual, year Starts end of SEPtember",
        "YS-OCT": "Annual, year Starts end of OCTober",
        "YS-NOV": "Annual, year Starts end of NOVember",
        "YS-DEC": "Annual, year Starts end of DECember",
        "BYE": "Business Annual end",
        "BYE-JAN": "Business Annual, business year ends end of JANuary",
        "BYE-FEB": "Business Annual, business year ends end of FEBruary",
        "BYE-MAR": "Business Annual, business year ends end of MARch",
        "BYE-APR": "Business Annual, business year ends end of APRil",
        "BYE-MAY": "Business Annual, business year ends end of MAY",
        "BYE-JUN": "Business Annual, business year ends end of JUNe",
        "BYE-JUL": "Business Annual, business year ends end of JULy",
        "BYE-AUG": "Business Annual, business year ends end of AUGust",
        "BYE-SEP": "Business Annual, business year ends end of SEPtember",
        "BYE-OCT": "Business Annual, business year ends end of OCTober",
        "BYE-NOV": "Business Annual, business year ends end of NOVember",
        "BYE-DEC": "Business Annual, business year ends end of DECember",
        "BYS": "Business Annual Start",
        "BYS-JAN": "Business Annual Start, business year starts end of JANuary",
        "BYS-FEB": "Business Annual Start, business year starts end of FEBruary",
        "BYS-MAR": "Business Annual Start, business year starts end of MARch",
        "BYS-APR": "Business Annual Start, business year starts end of APRil",
        "BYS-MAY": "Business Annual Start, business year starts end of MAY",
        "BYS-JUN": "Business Annual Start, business year starts end of JUNe",
        "BYS-JUL": "Business Annual Start, business year starts end of JULy",
        "BYS-AUG": "Business Annual Start, business year starts end of AUGust",
        "BYS-SEP": "Business Annual Start, business year starts end of SEPtember",
        "BYS-OCT": "Business Annual Start, business year starts end of OCTober",
        "BYS-NOV": "Business Annual Start, business year starts end of NOVember",
        "BYS-DEC": "Business Annual Start, business year starts end of DECember",
    },
}

docstrings = {
    "por": """por
        [optional, default is False]

        The `por` keyword adjusts the operation of `start_date` and
        `end_date`

        If "False" (the default) choose the indices in the time-series
        between `start_date` and `end_date`.  If "True" and if `start_date`
        or `end_date` is outside of the existing time-series will fill the
        time-series with missing values to include the exterior
        `start_date` or `end_date`.""",
    "lat": """lat
        The latitude of the point. North hemisphere is positive from 0 to
        90. South hemisphere is negative from 0 to -90.""",
    "lon": """lon
        The longitude of the point.  Western hemisphere (west of Greenwich
        Prime Meridian) is negative 0 to -180.  The eastern hemisphere
        (east of the Greenwich Prime Meridian) is positive 0 to 180.""",
    "target_units": """target_units: str
        [optional, default is None, transformation]

        The purpose of this option is to specify target units for unit
        conversion.  The source units are specified in the header line of
        the input or using the 'source_units' keyword.

        The units of the input time-series or values are specified as the
        second field of a ':' delimited name in the header line of the
        input or in the 'source_units' keyword.

        Any unit string compatible with the 'pint' library can be used.

        This option will also add the 'target_units' string to the
        column names.""",
    "source_units": """source_units: str
        [optional, default is None, transformation]

        If unit is specified for the column as the second field of a ':'
        delimited column name, then the specified units and the
        'source_units' must match exactly.

        Any unit string compatible with the 'pint' library can be used.""",
    "names": """names: str
        [optional, default is None, transformation]

        If None, the column names are taken from the first row after
        'skiprows' from the input dataset.

        MUST include a name for all columns in the input dataset, including
        the index column.""",
    "index_type": """index_type : str
        [optional, default is 'datetime', output format]

        Can be either 'number' or 'datetime'.  Use 'number' with index
        values that are Julian dates, or other epoch reference.""",
    "input_ts": """input_ts : str
        [optional though required if using within Python, default is '-'
        (stdin)]

        Whether from a file or standard input, data requires a single line
        header of column names.  The default header is the first line of
        the input, but this can be changed for CSV files using the
        'skiprows' option.

        Most common date formats can be used, but the closer to ISO 8601
        date/time standard the better.

        Comma-separated values (CSV) files or tab-separated values (TSV)::

            File separators will be automatically detected.

            Columns can be selected by name or index, where the index for
            data columns starts at 1.

        Command line examples:

            +---------------------------------+---------------------------+
            | Keyword Example                 | Description               |
            +=================================+===========================+
            | --input_ts=fn.csv               | read all columns from     |
            |                                 | 'fn.csv'                  |
            +---------------------------------+---------------------------+
            | --input_ts=fn.csv,2,1           | read data columns 2 and 1 |
            |                                 | from 'fn.csv'             |
            +---------------------------------+---------------------------+
            | --input_ts=fn.csv,2,skiprows=2  | read data column 2 from   |
            |                                 | 'fn.csv', skipping first  |
            |                                 | 2 rows so header is read  |
            |                                 | from third row            |
            +---------------------------------+---------------------------+
            | --input_ts=fn.xlsx,2,Sheet21    | read all data from 2nd    |
            |                                 | sheet all data from       |
            |                                 | "Sheet21" of 'fn.xlsx'    |
            +---------------------------------+---------------------------+
            | --input_ts=fn.hdf5,Table12,T2   | read all data from table  |
            |                                 | "Table12" then all data   |
            |                                 | from table "T2" of        |
            |                                 | 'fn.hdf5'                 |
            +---------------------------------+---------------------------+
            | --input_ts=fn.wdm,210,110       | read DSNs 210, then 110   |
            |                                 | from 'fn.wdm'             |
            +---------------------------------+---------------------------+
            | --input_ts='-'                  | read all columns from     |
            |                                 | standard input (stdin)    |
            +---------------------------------+---------------------------+
            | --input_ts='-' --columns=4,1    | read column 4 and 1 from  |
            |                                 | standard input (stdin)    |
            +---------------------------------+---------------------------+

        If working with CSV or TSV files you can use redirection rather
        than use `--input_ts=fname.csv`.  The following are identical:

        From a file:

            command subcmd --input_ts=fname.csv

        From standard input (since '--input_ts=-' is the default:

            command subcmd < fname.csv

        Can also combine commands by piping:

            command subcmd < filein.csv | command subcmd1 > fileout.csv

        Python library examples::

            You must use the `input_ts=...` option where `input_ts` can be
            one of a [pandas DataFrame, pandas Series, dict, tuple, list,
            StringIO, or file name].""",
    "columns": """columns
        [optional, defaults to all columns, input filter]

        Columns to select out of input.  Can use column names from the
        first line header or column numbers.  If using numbers, column
        number 1 is the first data column.  To pick multiple columns;
        separate by commas with no spaces. As used in `toolbox_utils pick`
        command.

        This solves a big problem so that you don't have to create a data
        set with a certain column order, you can rearrange columns when
        data is read in.""",
    "start_date": """start_date : str
        [optional, defaults to first date in time-series, input filter]

        The start_date of the series in ISOdatetime format, or 'None' for
        beginning.""",
    "end_date": """end_date : str
        [optional, defaults to last date in time-series, input filter]

        The end_date of the series in ISOdatetime format, or 'None' for
        end.""",
    "dropna": """dropna : str
        [optional, defauls it 'no', input filter]

        Set `dropna` to 'any' to have records dropped that have NA value in
        any column, or 'all' to have records dropped that have NA in all
        columns. Set to 'no' to not drop any records.  The default is 'no'.""",
    "print_input": """print_input
        [optional, default is False, output format]

        If set to 'True' will include the input columns in the output
        table.""",
    "round_index": """round_index
        [optional, default is None which will do nothing to the index,
        output format]

        Round the index to the nearest time point.  Can significantly
        improve the performance since can cut down on memory and processing
        requirements, however be cautious about rounding to a very course
        interval from a small one.  This could lead to duplicate values in
        the index.""",
    "float_format": """float_format
        [optional, output format]

        Format for float numbers.""",
    "tablefmt": """tablefmt : str
        [optional, default is 'csv', output format]

        The table format.  Can be one of 'csv', 'tsv', 'plain', 'simple',
        'grid', 'pipe', 'orgtbl', 'rst', 'mediawiki', 'latex', 'latex_raw'
        and 'latex_booktabs'.""",
    "header": """header : str
        [optional, default is 'default', output format]

        This is if you want a different header than is the default for this
        output table.  Pass a list with string column names for each column
        in the table.""",
    "pandas_offset_codes": """

        +-------+---------------+
        | Alias | Description   |
        +=======+===============+
        | ns    | Nanoseconds   |
        +-------+---------------+
        | us    | microseconds  |
        +-------+---------------+
        | ms    | milliseconds  |
        +-------+---------------+
        | s     | Secondly      |
        +-------+---------------+
        | min   | Minutely      |
        +-------+---------------+
        | h     | Hourly        |
        +-------+---------------+
        | D     | calendar Day  |
        +-------+---------------+
        | W     | Weekly        |
        +-------+---------------+
        | ME    | Month end     |
        +-------+---------------+
        | MS    | Month Start   |
        +-------+---------------+
        | QE    | Quarter end   |
        +-------+---------------+
        | QS    | Quarter Start |
        +-------+---------------+
        | YE    | Annual end    |
        +-------+---------------+
        | YS    | Annual Start  |
        +-------+---------------+

        Business offset codes.

        +-------+------------------------------------+
        | Alias | Description                        |
        +=======+====================================+
        | B     | Business day                       |
        +-------+------------------------------------+
        | BME   | Business Month end                 |
        +-------+------------------------------------+
        | BMS   | Business Month Start               |
        +-------+------------------------------------+
        | BQE   | Business Quarter end               |
        +-------+------------------------------------+
        | BQS   | Business Quarter Start             |
        +-------+------------------------------------+
        | BYE   | Business Annual end                |
        +-------+------------------------------------+
        | BYS   | Business Annual Start              |
        +-------+------------------------------------+
        | C     | Custom business day (experimental) |
        +-------+------------------------------------+
        | CBME  | Custom Business Month end          |
        +-------+------------------------------------+
        | CBMS  | Custom Business Month Start        |
        +-------+------------------------------------+

        Weekly has the following anchored frequencies:

        +-------+-------------+-------------------------------+
        | Alias | Equivalents | Description                   |
        +=======+=============+===============================+
        | W-SUN | W           | Weekly frequency (SUNdays)    |
        +-------+-------------+-------------------------------+
        | W-MON |             | Weekly frequency (MONdays)    |
        +-------+-------------+-------------------------------+
        | W-TUE |             | Weekly frequency (TUEsdays)   |
        +-------+-------------+-------------------------------+
        | W-WED |             | Weekly frequency (WEDnesdays) |
        +-------+-------------+-------------------------------+
        | W-THU |             | Weekly frequency (THUrsdays)  |
        +-------+-------------+-------------------------------+
        | W-FRI |             | Weekly frequency (FRIdays)    |
        +-------+-------------+-------------------------------+
        | W-SAT |             | Weekly frequency (SATurdays)  |
        +-------+-------------+-------------------------------+

        Quarterly frequencies (Q, BQ, QS, BQS) and annual frequencies (A,
        BA, AS, BAS) replace the "x" in the "Alias" column to have the
        following anchoring suffixes:

        +-------+----------+-------------+----------------------------+
        | Alias | Examples | Equivalents | Description                |
        +=======+==========+=============+============================+
        | x-DEC | YE-DEC   | YE QE YS QS | year ends end of DECember  |
        |       | QE-DEC   |             |                            |
        |       | YS-DEC   |             |                            |
        |       | QS-DEC   |             |                            |
        +-------+----------+-------------+----------------------------+
        | x-JAN |          |             | year ends end of JANuary   |
        +-------+----------+-------------+----------------------------+
        | x-FEB |          |             | year ends end of FEBruary  |
        +-------+----------+-------------+----------------------------+
        | x-MAR |          |             | year ends end of MARch     |
        +-------+----------+-------------+----------------------------+
        | x-APR |          |             | year ends end of APRil     |
        +-------+----------+-------------+----------------------------+
        | x-MAY |          |             | year ends end of MAY       |
        +-------+----------+-------------+----------------------------+
        | x-JUN |          |             | year ends end of JUNe      |
        +-------+----------+-------------+----------------------------+
        | x-JUL |          |             | year ends end of JULy      |
        +-------+----------+-------------+----------------------------+
        | x-AUG |          |             | year ends end of AUGust    |
        +-------+----------+-------------+----------------------------+
        | x-SEP |          |             | year ends end of SEPtember |
        +-------+----------+-------------+----------------------------+
        | x-OCT |          |             | year ends end of OCTober   |
        +-------+----------+-------------+----------------------------+
        | x-NOV |          |             | year ends end of NOVember  |
        +-------+----------+-------------+----------------------------+

        """,
    "plotting_position_table": """

        +------------+--------+----------------------+--------------------+
        | Name       | a      | Equation             | Description        |
        |            |        | (i-a)/(n+1-2*a)      |                    |
        +============+========+======================+====================+
        | weibull    | 0      | i/(n+1)              | mean of sampling   |
        | (default)  |        |                      | distribution       |
        +------------+--------+----------------------+--------------------+
        | filliben   | 0.3175 | (i-0.3175)/(n+0.365) |                    |
        +------------+--------+----------------------+--------------------+
        | yu         | 0.326  | (i-0.326)/(n+0.348)  |                    |
        +------------+--------+----------------------+--------------------+
        | tukey      | 1/3    | (i-1/3)/(n+1/3)      | approx. median of  |
        |            |        |                      | sampling           |
        |            |        |                      | distribution       |
        +------------+--------+----------------------+--------------------+
        | blom       | 0.375  | (i-0.375)/(n+0.25)   |                    |
        +------------+--------+----------------------+--------------------+
        | cunnane    | 2/5    | (i-2/5)/(n+1/5)      | subjective         |
        +------------+--------+----------------------+--------------------+
        | gringorton | 0.44   | (1-0.44)/(n+0.12)    |                    |
        +------------+--------+----------------------+--------------------+
        | hazen      | 1/2    | (i-1/2)/n            | midpoints of n     |
        |            |        |                      | equal intervals    |
        +------------+--------+----------------------+--------------------+
        | larsen     | 0.567  | (i-0.567)/(n-0.134)  |                    |
        +------------+--------+----------------------+--------------------+
        | gumbel     | 1      | (i-1)/(n-1)          | mode of sampling   |
        |            |        |                      | distribution       |
        +------------+--------+----------------------+--------------------+
        | california | NA     | i/n                  |                    |
        +------------+--------+----------------------+--------------------+

        Where 'i' is the sorted rank of the y value, and 'n' is the total
        number of values to be plotted.

        The 'blom' plotting position is also known as the 'Sevruk and
        Geiger'.""",
    "clean": """clean
        [optional, default is False, input filter]

        The 'clean' command will repair a input index, removing duplicate
        index values and sorting.""",
    "groupby": """groupby: str
        [optional, default is None, transformation]

        The pandas offset code to group the time-series data into.
        A special code is also available to group 'months_across_years'
        that will group into twelve monthly categories across the entire
        time-series.""",
    "force_freq": """force_freq: str
        [optional, output format]

        Force this frequency for the output.  Typically you will only want
        to enforce a smaller interval where toolbox_utils will insert
        missing values as needed.  WARNING: you may lose data if not
        careful with this option.  In general, letting the algorithm
        determine the frequency should always work, but this option will
        override.  Use PANDAS offset codes.""",
    "output_names": """output_names: str
        [optional, output_format]

        The toolbox_utils will change the names of the output columns to
        include some record of the operations used on each column.  The
        `output_names` will override that feature.  Must be a list or tuple
        equal to the number of columns in the output data.""",
}


def flatten(list_of_lists: list | tuple) -> list:
    """
    Recursively flatten a list of lists or tuples into a single list.

    Parameters
    ----------
    list_of_lists
        A list of lists or tuples to flatten.

    Returns
    -------
    flatten
        A single list of all the values in the input list.
    """
    if isinstance(list_of_lists, (list, tuple)):
        if not list_of_lists:
            return list_of_lists

        if isinstance(list_of_lists[0], (list, tuple)):
            return list(flatten(list_of_lists[0])) + list(flatten(list_of_lists[1:]))

        return list(list_of_lists[:1]) + list(flatten(list_of_lists[1:]))

    return list_of_lists


@validate_call
def stride_and_unit(sunit: str) -> tuple[str, int]:
    """
    Split a stride/unit combination into component parts.

    Parameters
    ----------
    sunit
        A stride/unit combination.

    Returns
    -------
    stride_and_unit
        A tuple of the stride and unit.
    """
    if sunit is None:
        return sunit
    unit = sunit.lstrip("+-. 1234567890")
    sunit = sunit[: sunit.index(unit)]
    stride = int(sunit) if sunit else 1

    return unit, stride


@validate_call
def set_ppf(ptype: Literal["norm", "lognorm", "weibull"] | None) -> Callable:
    """
    Return correct Percentage Point Function for `ptype`.

    Parameters
    ----------
    ptype
        The type of distribution to use.

    Returns
    -------
    set_ppf
        The Percentage Point Function for the specified distribution.
    """
    if ptype == "norm":
        ppf = norm.ppf
    elif ptype == "lognorm":
        ppf = lognorm.freeze(0.5, loc=0).ppf
    elif ptype == "weibull":

        def ppf(y_vals):
            """Percentage Point Function for the weibull distribution."""

            return np.log(-np.log(1 - np.array(y_vals)))

    elif ptype is None:

        def ppf(y_vals):
            return y_vals

    return ppf


@validate_call
def _handle_curly_braces_in_docstring(input_str: str, **kwargs) -> str:
    """Replace missing keys with a pattern."""
    ret = "{{{}}}"
    try:
        return input_str.format(**kwargs)
    except KeyError as exc:
        keyname = exc.args[0]

        return _handle_curly_braces_in_docstring(
            input_str, **{keyname: ret.format(keyname)}, **kwargs
        )


@validate_call
def copy_doc(source: Callable) -> Callable:
    """
    Copy docstring from source.

    Parameters
    ----------
    source
        Function to take doc string from.

    Returns
    -------
    copy_doc
        Wrapped function that has docstring from `source`.
    """

    def wrapper_copy_doc(func: Callable) -> Callable:
        if source.__doc__:
            func.__doc__ = source.__doc__

        return func

    return wrapper_copy_doc


@validate_call
def doc(fdict: dict) -> Callable:
    """
    Return a decorator that formats a docstring.

    Uses a template docstring replacing ${key} with fdict[key] from passed
    in dictionary.

    Parameters
    ----------
    fdict
        Dictionary of strings with values to replace {keys} in docstring.

    Returns
    -------
    doc
        Function with docstring formatted with fdict.
    """

    def outer_func(inner_func):
        inner_func.__doc__ = Template(inner_func.__doc__).safe_substitute(**fdict)

        return inner_func

    return outer_func


@validate_call(config={"arbitrary_types_allowed": True})
@doc(docstrings)
def set_plotting_position(
    cnt: int | int64,
    plotting_position: float
    | Literal[
        "weibull",
        "benard",
        "bos-levenbach",
        "filliben",
        "yu",
        "tukey",
        "blom",
        "cunnane",
        "gringorton",
        "hazen",
        "larsen",
        "gumbel",
        "california",
    ] = "weibull",
) -> ndarray:
    """
    Create plotting position 1D array using linspace.

    {plotting_position_table}

    Parameters
    ----------
    cnt
        The number of values to create plotting positions for.
    plotting_position
        The plotting position to use.  If a float, the plotting position
        will be used as is.  If a string, the plotting position will be
        looked up in the plotting position dictionary.

    Returns
    -------
    set_plotting_position
        The plotting position array.
    """
    ppdict: dict[str, float] = {
        "weibull": 0,
        "benard": 0.3,
        "filliben": 0.3175,
        "yu": 0.326,
        "tukey": 1 / 3,
        "blom": 0.375,
        "cunnane": 2 / 5,
        "gringorton": 0.44,
        "hazen": 1 / 2,
        "larsen": 0.567,
        "gumbel": 1,
    }

    if plotting_position == "california":
        return np.linspace(1.0 / cnt, 1.0, cnt)
    coeff: float = ppdict.get(plotting_position, plotting_position)
    index = np.arange(1, cnt + 1)

    return (index - coeff) / float(cnt + 1 - 2 * coeff)


@validate_call
def parsedate(
    dstr: Any | None, strftime: Any | None = None, settings: Any | None = None
) -> datetime.datetime:
    """
    Use dateparser to parse a wide variety of dates.

    Used for start and end dates.

    Parameters
    ----------
    dstr
        The date string to parse.
    strftime
        The format to return the date string in.
    settings
        The settings to use for dateparser.parse.

    Returns
    -------
    parsedate
        The parsed date.
    """
    # The API should boomerang a datetime.datetime instance and None.
    if dstr is None:
        return dstr
    if isinstance(dstr, datetime.datetime):
        return dstr if strftime is None else dstr.strftime(strftime)

    try:
        pdate = pd.to_datetime(dstr)
    except ValueError:
        pdate = dateparser.parse(dstr, settings=settings)

    if pdate is None:
        raise ValueError(error_wrapper(f"""Could not parse date string '{dstr}'. """))

    return pdate if strftime is None else pdate.strftime(strftime)


def about(name: str):
    """
    Print generic 'about' information used across all toolboxes.

    Parameters
    ----------
    name
        The name of the package to print information for.

    Returns
    -------
    about
        Prints information to stdout.
    """
    dist = distribution(name.split(".")[0])
    about_dict = OrderedDict()
    about_dict["package_name"] = dist.name
    about_dict["package_version"] = dist.version
    about_dict["platform_architecture"] = platform.architecture()
    about_dict["platform_machine"] = platform.machine()
    about_dict["platform"] = platform.platform()
    about_dict["platform_processor"] = platform.processor()
    about_dict["platform_python_build"] = platform.python_build()
    about_dict["platform_python_compiler"] = platform.python_compiler()
    about_dict["platform_python_branch"] = platform.python_branch()
    about_dict["platform_python_implementation"] = platform.python_implementation()
    about_dict["platform_python_revision"] = platform.python_revision()
    about_dict["platform_python_version"] = platform.python_version()
    about_dict["platform_release"] = platform.release()
    about_dict["platform_system"] = platform.system()
    about_dict["platform_version"] = platform.version()
    return about_dict


def _round_index(ntsd: DataFrame, round_index: str | None = None) -> DataFrame:
    """
    Round the index, typically time, to the nearest interval.

    Parameters
    ----------
    ntsd
        The dataframe to round the index of.
    round_index
        The interval to round the index to.

    Returns
    -------
    _round_index
        The dataframe with the rounded index.
    """
    if round_index is None:
        return ntsd
    ntsd.index = ntsd.index.round(round_index)

    return ntsd


def _pick_column_or_value(tsd: DataFrame, var):
    """
    Return a keyword value or a time-series.

    Parameters
    ----------
    tsd
        The time-series dataframe that contains the column `var`.  If `var`
        is not a column in `tsd`, then it is assumed to be a value.
    var
        The column name to return from `tsd`.

    Returns
    -------
    _pick_column_or_value
        The column from `tsd` or the value of `var`.
    """
    try:
        var = np.array([float(var)])
    except ValueError:
        var = tsd.loc[:, var].values

    return var


def make_list(
    *strorlist: str | list,
    n: int | None = None,
    sep: str = ",",
    flat: bool = True,
) -> Any:
    """
    Normalize strings, converting to numbers or lists.

    Parameters
    ----------
    strorlist
        The string or list to normalize.
    n
        The number of elements to return.  If None, then return all
        elements.
    sep
        The separator to use when splitting a string.
    flat
        Whether to flatten the list.

    Returns
    -------
    make_list
        The normalized list.
    """
    # Pre-process
    if isinstance(strorlist, (list, tuple)) and flat:
        strorlist = flatten(strorlist)

    if isinstance(strorlist, (list, tuple)) and len(strorlist) == 1:
        # Normalize lists and tuples of length 1 to scalar for
        # further processing.
        strorlist = strorlist[0]

    if isinstance(strorlist, (int, float)):
        # 1      -> [1]
        # 1.2    -> [1.2]
        strorlist = [strorlist]

    # Boomerang
    if isinstance(strorlist, Path):
        return [strorlist]

    if isinstance(strorlist, (pd.DataFrame, pd.Series)):
        return [pd.DataFrame(strorlist)]

    if strorlist is None or strorlist in ("None", "", b"None", b""):
        # None -> None
        # 'None' -> None
        # ''     -> None
        return None

    if isinstance(strorlist, (StringIO, BytesIO)):
        return strorlist

    if isinstance(strorlist, (str, bytes)):
        # Anything other than a scalar int or float continues.
        # '1'   -> [1]
        # '5.7' -> [5.7]
        try:
            return [int(strorlist)]
        except ValueError:
            with suppress(ValueError):
                return [float(strorlist)]

        # Deal with str or bytes.
        strorlist = strorlist.strip()

        if isinstance(strorlist, str) and ("\r" in strorlist or "\n" in strorlist):
            return [StringIO(strorlist)]

        if isinstance(strorlist, bytes) and (b"\r" in strorlist or b"\n" in strorlist):
            return [BytesIO(strorlist)]

        strorlist = strorlist.split(
            sep if isinstance(strorlist, str) else bytes(sep, encoding="utf8")
        )

    # At this point 'strorlist' variable should be a list or tuple.
    if n is None:
        n = len(strorlist)

    if len(strorlist) != n:
        raise ValueError(
            error_wrapper(
                f"""
                The list {strorlist} should have {n} members
                according to function requirements. """
            )
        )

    # [1, 2, 3]          -> [1, 2, 3]
    # ['1', '2']         -> [1, 2]

    # [1, 'er', 5.6]     -> [1, 'er', 5.6]
    # [1,'er',5.6]       -> [1, 'er', 5.6]
    # ['1','er','5.6']   -> [1, 'er', 5.6]

    # ['1','','5.6']     -> [1, None, 5.6]
    # ['1','None','5.6'] -> [1, None, 5.6]

    ret = []

    for each in strorlist:
        if isinstance(each, (type(None), int, float, pd.DataFrame, pd.Series, Path)):
            ret.append(each)
            continue

        if not flat and isinstance(each, (list, tuple)):
            ret.append(each)
            continue

        if each is None or each.strip() == "" or each == "None":
            ret.append(None)
            continue

        try:
            ret.append(int(each))
        except ValueError:
            try:
                ret.append(float(each))
            except ValueError:
                ret.append(each)

    return ret


def make_iloc(columns: list, col_list: list):
    """
    Imitates the .ix option with subtracting 1 to convert.

    Parameters
    ----------
    columns
        The list of column names.
    col_list
        The list of column names or indices.

    Returns
    -------
    make_iloc : list
        The list of column indices.
    """
    # ["1", "Value2"]    ->    [0, "Value2"]
    # [1, 2, 3]          ->    [0, 1, 2]
    col_list = make_list(col_list)
    ntestc = []

    for i in col_list:
        try:
            ntestc.append(int(i) - 1)
        except ValueError:
            ntestc.append(columns.index(i))

    return ntestc


# NOT SET YET...
#
# Take `air_pressure` from df.loc[:, 1]
# Take `short_wave_rad` from df.loc[:, 'swaverad']
# The `temperature` keyword is set to 23.4 for all time periods
# The `wind_speed` keyword is set to 2.4 and 3.1 in turn
#
# Will output two columns, one with wind_speed equal to 2.4, the next
# with wind_speed equal to 3.1.
#
# API:
# testfunction(input_ts=df,
#              air_pressure='_1',
#              short_wave_rad='swaverad',
#              temperature=23.4,
#              wind_speed=[2.4, 3.1])
#             )
#
# CLI:
# mettoolbox testfunction --air_pressure=_1 \
#                         --short_wave_rad=swaverad \
#                         --temperature 23.4 \
#                         --wind_speed 2.4,3.1 < df.csv


def _normalize_units(
    ntsd: DataFrame,
    source_units: str | None,
    target_units: str | None,
    source_units_required: bool = False,
) -> DataFrame:
    """
    Following is aspirational and may not reflect the code.

    +--------------+--------------+--------------+--------------+--------------+
    | INPUT        | INPUT        | INPUT        | RETURN       | RETURN       |
    | ntsd.columns | source_units | target_units | source_units | target_units |
    +==============+==============+==============+==============+==============+
    | ["col1:cm",  | ["ft", "cm"] | ["m", "cm"]  | ValueError   |              |
    | "col2:cm"]   |              |              |              |              |
    +--------------+--------------+--------------+--------------+--------------+
    | ["col1:cm",  | ["cm"]       | ["ft"]       | ValueError   |              |
    | "col2:cm"]   |              |              |              |              |
    +--------------+--------------+--------------+--------------+--------------+
    | ["col1:cm",  | ["cm"]       | ["ft"]       | ["cm", ""]   | ["ft", ""]   |
    | "col2"]      |              |              |              |              |
    +--------------+--------------+--------------+--------------+--------------+
    | ["col1",     | ["", "cm"]   | ["", "ft"]   | ["", "cm"]   | ["", "ft"]   |
    | "col2:cm"]   |              |              |              |              |
    +--------------+--------------+--------------+--------------+--------------+
    |              | ["cm"]       | ["ft"]       | ["cm"]       | ["ft"]       |
    +--------------+--------------+--------------+--------------+--------------+
    | ["cm"]       | None         | ["ft"]       | ["cm"]       | ["ft"]       |
    +--------------+--------------+--------------+--------------+--------------+

    Parameters
    ----------
    ntsd : DataFrame
        The input time series data.
    source_units : str, list, or None
        The units of the input time series data.
    target_units : str, list, or None
        The units of the output time series data.
    source_units_required : bool
        Whether or not the source units are required.

    Returns
    -------
    ntsd : DataFrame
        The time series data with the converted units.
    """
    # Enforce DataFrame
    ntsd = pd.DataFrame(ntsd)

    target_units = make_list(target_units, n=len(ntsd.columns))
    if target_units is None:
        return ntsd
    target_units = ["" if i is None else i for i in target_units]

    isource_units = make_list(source_units, n=len(ntsd.columns))
    if isource_units is not None:
        isource_units = ["" if i is None else i for i in isource_units]

    # Create completely filled list of units from the column names.
    tsource_units = []

    for column_name in ntsd.columns:
        if isinstance(column_name, (str, bytes)):
            words = column_name.split(":")

            if len(words) >= 2:
                tsource_units.append(words[1])
            else:
                tsource_units.append("")
        else:
            tsource_units.append(column_name)

    # Combine isource_units and tsource_units into stu.
    stu = []
    if isource_units is not None:
        for isource, tsource in zip(isource_units, tsource_units):
            if not tsource:
                tsource = isource

            if isource != tsource:
                raise ValueError(
                    error_wrapper(
                        f"""
                        The units specified by the "source_units" keyword and
                        in the second ":" delimited field in the DataFrame
                        column name must match.

                        "source_unit" keyword is {isource_units} Column name
                        source units are {tsource_units}"""
                    )
                )
            stu.append(tsource)
    else:
        stu = ["" for _ in ntsd.columns]

    if source_units_required and "" in stu:
        raise ValueError(
            error_wrapper(
                f"""
                Source units must be specified either using "source_units"
                keyword of in the second ":" delimited field in the column
                name.  Instead you have {stu}. """
            )
        )
    names = []

    for inx, unit in enumerate(stu):
        if isinstance(ntsd.columns[inx], (str, bytes)):
            words = ntsd.columns[inx].split(":")

            if unit:
                tmpname = ":".join([words[0], unit])

                if len(words) > 2:
                    tmpname = f"{tmpname}:{':'.join(words[2:])}"
                names.append(tmpname)
            else:
                names.append(":".join(words))
        else:
            names.append(ntsd.columns[inx])
    ntsd.columns = names

    if stu is None and target_units is not None:
        raise ValueError(
            error_wrapper(
                f"""
                To specify target_units, you must also specify source_units.
                You can specify source_units either by using the `source_units`
                keyword or placing in the name of the data column as the second
                ':' separated field.

                The `source_units` keyword must specify units that are
                convertible to the `target_units`: {target_units} """
            )
        )

    # Convert source_units to target_units.

    if target_units is not None:
        ncolumns = []

        for inx, colname in enumerate(ntsd.columns):
            if isinstance(colname, (str, bytes)):
                words = colname.split(":")

                if words:
                    # convert units in words[1] to units in target_units[inx]
                    try:
                        # Would be nice in the future to carry around units,
                        # however at the moment most toolbox_utils functions will
                        # not work right with units specified.
                        # This single command uses pint to convert units and
                        # the "np.array(..., dtype=float)" command removes pint
                        # units from the converted pandas Series.
                        ntsd[colname] = np.array(
                            pd.Series(
                                ntsd[colname].astype(float), dtype=f"pint[{words[1]}]"
                            ).pint.to(target_units[inx]),
                            dtype=float,
                        )
                        words[1] = target_units[inx]
                    except AttributeError as exc:
                        raise ValueError(
                            error_wrapper(
                                f"""
                                No conversion between {words[1]} and
                                {target_units[inx]}."""
                            )
                        ) from exc
                ncolumns.append(":".join(words))
            else:
                ncolumns.append(colname)
        ntsd.columns = ncolumns

    return memory_optimize(ntsd)


def get_default_args(func: Callable) -> dict[str, Any]:
    """
    Get default arguments of the function through inspection.

    Parameters
    ----------
    func
        The function to inspect.

    Returns
    -------
    get_default_args
        A dictionary of the default arguments of the function.
    """
    signature = inspect.signature(func)

    return {
        k: v.default
        for k, v in signature.parameters.items()
        if v.default is not inspect.Parameter.empty
    }


def transform_args(**trans_func_for_arg: dict) -> Callable:
    """
    Transforms function arguments before calling the function.

    Works with plain functions and bounded methods.

    Parameters
    ----------
    trans_func_for_arg
        Dictionary of functions keyed to argument names.

    Returns
    -------
    transform_args_decorator
        Decorator that transforms function arguments before calling the
        function.
    """

    def transform_args_decorator(func):
        sig = inspect.signature(func)

        @wraps(func)
        def transform_args_wrapper(*args, **kwargs):
            # get a {argname: argval, ...} dict from *args and **kwargs
            # Note: Didn't really need an if/else here but I am assuming
            # that getcallargs gives us an overhead that can be avoided if
            # there's only keyword args.
            val_of_argname = sig.bind(*args, **kwargs)
            val_of_argname.apply_defaults()

            for argname, trans_func in trans_func_for_arg.items():
                val_of_argname.arguments[argname] = trans_func(
                    val_of_argname.arguments[argname]
                )
            # apply transform functions to argument values

            return func(*val_of_argname.args, **val_of_argname.kwargs)

        return transform_args_wrapper

    return transform_args_decorator


class DataFramePipeline:
    """
    Encapsulates the data processing pipeline for time series data.

    This class provides a chainable interface for processing time series data
    through multiple transformation steps. Each step returns self to enable
    method chaining, making the processing order explicit and easy to follow.

    The processing pipeline includes:
    1. Read - Load data from input source(s)
    2. Rename columns - Apply custom column names
    3. Pick columns - Select specific columns
    4. Normalize units - Convert between source and target units
    5. Clean data - Sort and deduplicate
    6. Round index - Round index values to specified precision
    7. Detect frequency - Analyze and set data frequency
    8. Slice dates - Apply date range filtering
    9. Set index name - Assign appropriate index name
    10. Drop NA values - Remove null values
    11. Resample/groupby - Apply final grouping or resampling

    Attributes
    ----------
    data : pd.DataFrame or None
        The current data being processed. None until read() is called.
    config : dict
        Configuration parameters used throughout the pipeline.
    """

    def __init__(
        self,
        input_tsd=None,
        start_date=None,
        end_date=None,
        pick=None,
        force_freq=None,
        groupby=None,
        dropna="no",
        round_index=None,
        clean=False,
        target_units=None,
        source_units=None,
        source_units_required=False,
        bestfreq=True,
        extended_columns=False,
        index_type="datetime",
        names=None,
        por=False,
        rename_index=True,
    ):
        """
        Initialize the DataFramePipeline with configuration parameters.

        All parameters match common_kwds() for direct compatibility.
        """
        # Handle the deprecated 'por' parameter
        if por or force_freq:
            dropna = "no"

        self.config = {
            "input_tsd": input_tsd,
            "start_date": start_date,
            "end_date": end_date,
            "pick": pick if isinstance(pick, list) else make_list(pick),
            "force_freq": force_freq,
            "groupby": groupby,
            "dropna": dropna,
            "round_index": round_index,
            "clean": clean,
            "target_units": target_units
            if isinstance(target_units, list)
            else make_list(target_units),
            "source_units": source_units
            if isinstance(source_units, list)
            else make_list(source_units),
            "source_units_required": source_units_required,
            "bestfreq": bestfreq,
            "extended_columns": extended_columns,
            "index_type": index_type,
            "names": names if isinstance(names, list) else make_list(names),
            "rename_index": rename_index,
        }
        self.data = None

    def read(self):
        """
        Step 1: Read data from input source.

        Returns
        -------
        self
            Returns self to enable method chaining.
        """
        self.data = read_iso_ts(
            self.config["input_tsd"],
            extended_columns=self.config["extended_columns"],
            dropna=self.config["dropna"],
            index_type=self.config["index_type"],
            clean=self.config["clean"],
        )
        return self

    def rename_columns(self):
        """
        Step 2: Rename columns if names are provided.

        Returns
        -------
        self
            Returns self to enable method chaining.
        """
        if self.config["names"] is not None:
            self.data.columns = self.config["names"]
        return self

    def pick_columns(self):
        """
        Step 3: Pick/select specific columns.

        Returns
        -------
        self
            Returns self to enable method chaining.
        """
        self.data = _pick(self.data, self.config["pick"])
        return self

    def normalize_units(self):
        """
        Step 4: Normalize units between source and target.

        Returns
        -------
        self
            Returns self to enable method chaining.
        """
        self.data = _normalize_units(
            self.data,
            self.config["source_units"],
            self.config["target_units"],
            source_units_required=self.config["source_units_required"],
        )
        return self

    def clean_data(self):
        """
        Step 5: Sort index and remove duplicates if clean is enabled.

        Returns
        -------
        self
            Returns self to enable method chaining.
        """
        if self.config["clean"]:
            self.data = self.data.sort_index()
            self.data = self.data[~self.data.index.duplicated()]
        return self

    def round_index(self):
        """
        Step 6: Round index values to specified precision.

        Returns
        -------
        self
            Returns self to enable method chaining.
        """
        self.data = _round_index(self.data, round_index=self.config["round_index"])
        return self

    def detect_frequency(self):
        """
        Step 7: Detect and set data frequency.

        Returns
        -------
        self
            Returns self to enable method chaining.
        """
        if self.config["bestfreq"] and (
            self.data.index.is_unique or self.config["force_freq"]
        ):
            self.data = asbestfreq(self.data, force_freq=self.config["force_freq"])
        return self

    def slice_dates(self):
        """
        Step 8: Apply date range filtering.

        Returns
        -------
        self
            Returns self to enable method chaining.
        """
        self.data = _date_slice(
            self.data,
            start_date=self.config["start_date"],
            end_date=self.config["end_date"],
            por=self.config["dropna"] == "no",
        )
        return self

    def set_index_name(self):
        """
        Step 9: Set appropriate index name based on index type.

        Returns
        -------
        self
            Returns self to enable method chaining.
        """
        self.data = _set_index_name(self.data, self.config["rename_index"])
        return self

    def drop_na(self):
        """
        Step 10: Drop NA values if requested.

        Returns
        -------
        self
            Returns self to enable method chaining.
        """
        if self.config["dropna"] in ("any", "all"):
            self.data = self.data.dropna(axis="index", how=self.config["dropna"])
        else:
            with suppress(ValueError):
                if self.config["bestfreq"] and (
                    self.data.index.is_unique or self.config["force_freq"]
                ):
                    self.data = asbestfreq(
                        self.data, force_freq=self.config["force_freq"]
                    )
        return self

    def resample_groupby(self):
        """
        Step 11: Apply final resampling or groupby operation.

        Returns
        -------
        pd.DataFrame or pd.core.groupby.GroupBy or pd.core.resample.Resampler
            The final processed data, potentially as a grouped or resampled object.
        """
        if self.config["groupby"] is not None:
            if self.config["groupby"] == "months_across_years":
                return self.data.groupby(lambda x: x.month)
            return self.data.resample(self.config["groupby"])
        return self.data

    def execute(self):
        """
        Execute the complete pipeline in order.

        This method runs all processing steps in the correct order and returns
        the final result. It's a convenience method for the standard processing
        pipeline.

        Returns
        -------
        pd.DataFrame or pd.core.groupby.GroupBy or pd.core.resample.Resampler
            The processed data, potentially as a grouped or resampled object.
        """
        return (
            self.read()
            .rename_columns()
            .pick_columns()
            .normalize_units()
            .clean_data()
            .round_index()
            .detect_frequency()
            .slice_dates()
            .set_index_name()
            .drop_na()
            .resample_groupby()
        )


@transform_args(
    pick=make_list,
    names=make_list,
    source_units=make_list,
    target_units=make_list,
)
@validate_call
@doc(docstrings)
def common_kwds(
    input_tsd=None,
    start_date=None,
    end_date=None,
    pick: list[int | str] | None = None,
    force_freq: str | None = None,
    groupby: str | None = None,
    dropna: Literal["no", "any", "all"] | None = "no",
    round_index: str | None = None,
    clean: bool = False,
    target_units=None,
    source_units=None,
    source_units_required: bool = False,
    bestfreq: bool = True,
    extended_columns: bool = False,
    index_type: Literal["datetime", "number"] = "datetime",
    names: list[str] | str | None = None,
    por: bool = False,
    rename_index: bool = True,
):
    """
    Process all common_kwds across sub-commands into single function.

    The function applies transformations in the following order:

    1. **Read** - Load data from input source(s) using read_iso_ts()
    2. **Rename Columns** - Apply names if provided
    3. **Pick Columns** - Select specific columns if pick is specified
    4. **Normalize Units** - Convert between source and target units
    5. **Clean Data** - Sort index and remove duplicates if clean=True
    6. **Detect Frequency** - Apply bestfreq analysis if enabled
    7. **Slice Dates** - Apply date range filtering
    8. **Set Index Name** - Rename index based on its type
    9. **Drop NA Values** - Remove null values based on dropna parameter
    10. **Apply Groupby/Resample** - Final grouping or resampling if requested

    Parameters
    ----------
    ${input_ts}
        For per-file pandas read_csv/read_excel options (parse_dates, skiprows,
        index_col, usecols, etc.), use per-file dictionaries:
        ``input_tsd=[["file.csv", {"parse_dates": True, "skiprows": 2}]]``
    ${start_date}
    ${end_date}
    ${columns}
    ${force_freq}
        Also sets dropna="no" to prevent data loss during frequency analysis
    ${groupby}
        When groupby is specified, it takes precedence over dropna parameter
    ${dropna}
    ${round_index}
    ${clean}
    ${target_units}
    ${source_units}
    source_units_required : bool
        If the source_units are required, either in the DataFrame column
        name or the source_units keyword.
    bestfreq : bool
        Analyze the frequency of the data and return the best frequency.
        Automatic frequency detection is skipped for duplicate index values.
        Called twice in some paths (before and after date slicing) to analyze
        frequency at different stages
    extended_columns : bool
        Whether to create extended column names.
    ${index_type}
    ${names}
    ${por}
        Sets dropna="no" when True (preserves order, deprecated alias - for
        backward compatibility)

    Returns
    -------
    df : pandas.DataFrame
        DataFrame altered according to options.
    """
    # Use DataFramePipeline to encapsulate the processing pipeline
    result = DataFramePipeline(
        input_tsd=input_tsd,
        start_date=start_date,
        end_date=end_date,
        pick=pick,
        force_freq=force_freq,
        groupby=groupby,
        dropna=dropna,
        round_index=round_index,
        clean=clean,
        target_units=target_units,
        source_units=source_units,
        source_units_required=source_units_required,
        bestfreq=bestfreq,
        extended_columns=extended_columns,
        index_type=index_type,
        names=names,
        por=por,
        rename_index=rename_index,
    ).execute()

    # Final cleanup
    if isinstance(result, pd.DataFrame):
        result[result.isna()] = np.nan
        result.columns = [i.strip() if isinstance(i, str) else i for i in result.columns]
        result.index.name = result.index.name.strip()

    return result


def _set_index_name(ntsd: DataFrame, rename_index: bool) -> DataFrame:
    """
    Set appropriate index name based on index type.

    Parameters
    ----------
    ntsd : pandas.DataFrame
        DataFrame with the index to rename.
    rename_index : bool
        Whether to rename the index.

    Returns
    -------
    ntsd : pandas.DataFrame
        DataFrame with updated index name.
    """
    if not rename_index or (ntsd.index.name and "Datetime" in ntsd.index.name):
        return ntsd

    if isinstance(ntsd.index, pd.DatetimeIndex):
        timezone = ntsd.index.tz
        ntsd.index.name = f"Datetime:{timezone}" if timezone else "Datetime"
    elif isinstance(ntsd.index, pd.PeriodIndex):
        ntsd.index.name = "Period"
    else:
        ntsd.index.name = "UniqueID"

    return ntsd


def _should_wrap_as_single_source(inindat):
    """
    Check if input should be wrapped as a single source.

    Decide whether a list or tuple represents one source with selectors.

    Parameters
    ----------
    inindat : list | tuple
        Input data in list or tuple format.

    Returns
    -------
    bool
        True if the input should be wrapped as [inindat], False otherwise.

    Notes
    -----
    Single-source format: ["file.csv", 1, 2, "ColName"]
    Multi-source format: [["file1.csv", 1], ["file2.csv", 2]]

    Returns False if:
    - Already a multi-source format (contains a list/tuple)
    - Multiple filename strings (not mixed with column selectors)
    - Single string (already recognized as single-source)

    Returns True if:
    - Mixed format with filename + modifiers that need wrapping
    """
    if not isinstance(inindat, (list, tuple)) or not inindat:
        return False

    if any(isinstance(source, (tuple, list)) for source in inindat):
        return False

    # Multiple filename strings indicate multi-source
    if len(inindat) > 1 and all(isinstance(x, str) for x in inindat):
        return False

    # Single string is already single-source
    return not (len(inindat) == 1 and isinstance(inindat[0], str))


def _pick(tsd: DataFrame, columns: list[str | int]) -> DataFrame:
    """
    Pick columns from a DataFrame.

    Parameters
    ----------
    tsd : pandas.DataFrame
        DataFrame to pick columns from.
    columns
        Columns to pick.  Very important - I set the first data column
        number to 1!

    Returns
    -------
    tsd
        DataFrame with only the columns specified.
    """
    columns = make_list(columns)

    if not columns:
        return tsd
    ncolumns = []

    for i in columns:
        if i in tsd.columns:
            # if using column names
            ncolumns.append(tsd.columns.tolist().index(i))

            continue

        if i == tsd.index.name:
            # if wanting the index
            # making it -1 that will be evaluated later...
            ncolumns.append(-1)

            continue
        # if using column numbers
        try:
            target_col = int(i) - 1
        except ValueError as exc:
            raise ValueError(
                error_wrapper(
                    f"""
                    The name {i} isn't in the list of column names
                    {tsd.columns}. """
                )
            ) from exc

        if target_col < -1:
            raise ValueError(
                error_wrapper(
                    f"""
                    The requested column "{i}" must be greater than or equal to
                    0. First data column is 1, index is column 0. """
                )
            )

        if target_col > len(tsd.columns):
            raise ValueError(
                error_wrapper(
                    f"""
                    The request column index {i} must be less than or equal to
                    the number of columns {len(tsd.columns)}. """
                )
            )

        # columns names or numbers or index organized into
        # numbers in ncolumns
        ncolumns.append(target_col)

    if len(ncolumns) == 1 and ncolumns[0] != -1:
        return pd.DataFrame(tsd[tsd.columns[ncolumns]])

    newtsd = pd.DataFrame()

    for index, col in enumerate(ncolumns):
        if col == -1:
            # Use the -1 marker to indicate index
            jtsd = pd.DataFrame(tsd.index, index=tsd.index)
        else:
            try:
                jtsd = pd.DataFrame(tsd.iloc[:, col], index=tsd.index)
            except IndexError:
                jtsd = pd.DataFrame(tsd.loc[:, col], index=tsd.index)

        rsuffix = "_r" if index > 0 else ""
        newtsd = newtsd.join(jtsd, how="outer", rsuffix=rsuffix)

    return newtsd


def _date_slice(
    input_tsd: DataFrame,
    start_date: str | None = None,
    end_date: str | None = None,
    por=False,
) -> DataFrame:
    """
    Private function to slice time series.

    Parameters
    ----------
    input_tsd
        DataFrame to slice.
    start_date
        Start date of slice.  If None, use first date in input_tsd.
    end_date
        End date of slice.  If None, use last date in input_tsd.
    por
        If True, set start_date to first day of year and end_date to last
        day of year.

    Returns
    -------
    _date_slice
        Sliced DataFrame.
    """
    if start_date is None and end_date is None and (
        input_tsd.index.empty or not input_tsd.index.is_unique
    ):
        return input_tsd

    if input_tsd.index.inferred_type == "datetime64":
        start_date = pd.Timestamp(start_date or input_tsd.index[0])
        end_date = pd.Timestamp(end_date or input_tsd.index[-1])

        if input_tsd.index.tz is not None:
            try:
                start_date = start_date.tz_convert(input_tsd.index.tz)
            except TypeError:
                start_date = start_date.tz_localize(
                    input_tsd.index.tz, ambiguous=True, nonexistent="shift_forward"
                )
            try:
                end_date = end_date.tz_convert(input_tsd.index.tz)
            except TypeError:
                end_date = end_date.tz_localize(
                    input_tsd.index.tz, ambiguous=True, nonexistent="shift_forward"
                )

        input_tsd = input_tsd.loc[start_date:end_date]

        if len(input_tsd.index) == 0:
            return input_tsd

        if por is True:
            if start_date < input_tsd.index[0]:
                input_tsd = pd.concat([pd.DataFrame(index=[start_date]), input_tsd])

            if end_date > input_tsd.index[-1]:
                input_tsd = pd.concat([input_tsd, pd.DataFrame(index=[end_date])])
            if input_tsd.index.is_unique:
                input_tsd = asbestfreq(input_tsd)

    return input_tsd


_ANNUALS: dict[int, str] = {
    0: "DEC",
    1: "JAN",
    2: "FEB",
    3: "MAR",
    4: "APR",
    5: "MAY",
    6: "JUN",
    7: "JUL",
    8: "AUG",
    9: "SEP",
    10: "OCT",
    11: "NOV",
    12: "DEC",
}

_WEEKLIES = {0: "MON", 1: "TUE", 2: "WED", 3: "THU", 4: "FRI", 5: "SAT", 6: "SUN"}


def _replace_nan_with_na(data: DataFrame, freq="") -> DataFrame:
    """
    Replace NaN values with NA values.

    Parameters
    ----------
    data
        DataFrame to replace NaN values in.

    Returns
    -------
    _replace_nan_with_na
        DataFrame with NaN values replaced with NA values.
    """
    data = data.asfreq(freq) if freq else data
    with suppress(RecursionError):
        data = data.replace(np.nan, pd.NA)
    return data


def asbestfreq(data: DataFrame, force_freq: str | None = None) -> DataFrame:
    """
    Test to determine best frequency to represent data.

    This uses several techniques.

    +----------------------------------+---------------------------------------+
    | Test                             | return                                |
    +==================================+=======================================+
    | if index is not DateTimeIndex    | data                                  |
    +----------------------------------+---------------------------------------+
    | if force_freq                    | data.asfreq(force_freq)               |
    +----------------------------------+---------------------------------------+
    | if data.index.freq is not None   | data                                  |
    +----------------------------------+---------------------------------------+
    | if data.index.inferred_freq      | data.asfreq(data.index.inferred_freq) |
    +----------------------------------+---------------------------------------+
    | if pd.infer_freq successful      | data.asfreq(inferred_freq)            |
    | (fails if any values are         |                                       |
    | missing)                         |                                       |
    +----------------------------------+---------------------------------------+
    | if minimum interval less or      | data.asfreq(min_interval)             |
    | equal to weekly                  |                                       |
    +----------------------------------+---------------------------------------+
    | df.is_* functions determine if   | data.asfreq(determined_freq)          |
    | frequency YE, YS, Y-*, YS-*, Q,  |                                       |
    | QS, M, MS                        |                                       |
    +----------------------------------+---------------------------------------+
    | if still not found               | data.asfreq(None)                     |
    +----------------------------------+---------------------------------------+

    Parameters
    ----------
    data
        DataFrame to test.
    force_freq
        Force the frequency to this value.

    Returns
    -------
    asbestfreq
        DataFrame with index set to best frequency.
    """
    if not isinstance(data.index, pd.DatetimeIndex) or data.index.freq:
        return _replace_nan_with_na(data)

    if force_freq:
        return _replace_nan_with_na(data, freq=force_freq)

    ndata = data.dropna(how="all")

    # Since pandas doesn't set data.index.freq and data.index.freqstr when
    # using .asfreq, this function returns that PANDAS time offset alias code
    # also.  Not ideal at all.
    #
    # This gets most of the frequencies...
    if ndata.index.inferred_freq:
        with suppress(ValueError):
            return _replace_nan_with_na(data, freq=data.index.inferred_freq)

    if len(ndata) < 2:
        return ndata

    # pd.infer_freq would fail if given a large dataset
    slic = slice(None, 999) if len(ndata.index) > 1000 else slice(None, None)
    try:
        infer_freq = pd.infer_freq(ndata.index[slic])
    except ValueError:
        infer_freq = None
    if infer_freq:
        return _replace_nan_with_na(data, freq=infer_freq)

    data.index = data.index.astype("datetime64[ns]")
    ndiff = (
        ndata.index.astype("datetime64[ns]").values[1:]
        - ndata.index.astype("datetime64[ns]").values[:-1]
    ).astype("int64")

    if np.any(ndiff <= 0):
        raise ValueError(
            error_wrapper(
                f"""
                Duplicate or time reversal index entry at record
                {np.where(ndiff <= 0)[0][0] + 1} (start count at 0):
                "{data.index[:-1][ndiff <= 0][0]}".

                Perhaps use the "--clean" keyword on the CLI or "clean=True" if
                using Python API or edit the input data..
                """
            )
        )

    if len(ndiff) == 0:
        return _replace_nan_with_na(data)

    # Use the minimum of the intervals to test a new interval.
    # Should work for fixed intervals.
    ndiff = sorted(set(ndiff))
    ngcd = ndiff[0] if len(ndiff) == 1 else reduce(np.gcd, ndiff)
    ndiff = np.array(ndiff)
    # ngcd is the greatest common divisor of the intervals in nanoseconds.
    infer_freq = f"{ngcd}{pandas_offset_by_version('ns')}"
    if data.index.is_month_end.all() and all(ndiff >= 2_419_200_000_000_000):
        infer_freq = pandas_offset_by_version("ME")
        if np.all(data.index.month == data.index[0].month):
            # Actually yearly with different ends
            infer_freq = (
                f"{pandas_offset_by_version('YE')}-{_ANNUALS[data.index[0].month]}"
            )
    elif data.index.is_month_start.all() and all(ndiff >= 2_419_200_000_000_000):
        infer_freq = pandas_offset_by_version("MS")
        if np.all(data.index.month == data.index[0].month):
            # Actually yearly with different start
            infer_freq = (
                f"{pandas_offset_by_version('YS')}-{_ANNUALS[data.index[0].month - 1]}"
            )
    elif data.index.is_quarter_end.all() and all(ndiff >= 7_257_600_000_000_000):
        infer_freq = pandas_offset_by_version("QE")
    elif data.index.is_quarter_start.all() and all(ndiff >= 7_257_600_000_000_000):
        infer_freq = pandas_offset_by_version("QS")
    elif data.index.is_year_end.all() and all(ndiff >= 31_536_000_000_000_000):
        infer_freq = pandas_offset_by_version("YE")
    elif data.index.is_year_start.all() and all(ndiff >= 31_536_000_000_000_000):
        infer_freq = pandas_offset_by_version("YS")
    elif ngcd < 1_000:
        infer_freq = f"{ngcd}{pandas_offset_by_version('ns')}"
    elif ngcd % 604_800_000_000_000 == 0:
        infer_freq = f"{ngcd // 604_800_000_000_000}W"
        if np.all(data.index.dayofweek == data.index[0].dayofweek):
            infer_freq = f"{infer_freq}-{_WEEKLIES[data.index[0].dayofweek]}"
    elif ngcd % 86_400_000_000_000 == 0:
        infer_freq = f"{ngcd // 86_400_000_000_000}D"
    elif ngcd % 3_600_000_000_000 == 0:
        infer_freq = f"{ngcd // 3_600_000_000_000}{pandas_offset_by_version('h')}"
    elif ngcd % 60_000_000_000 == 0:
        infer_freq = f"{ngcd // 60_000_000_000}{pandas_offset_by_version('min')}"
    elif ngcd % 1_000_000_000 == 0:
        infer_freq = f"{ngcd // 1_000_000_000}{pandas_offset_by_version('s')}"
    elif ngcd % 1_000_000 == 0:
        infer_freq = f"{ngcd // 1_000_000}{pandas_offset_by_version('ms')}"
    elif ngcd % 1_000 == 0:
        infer_freq = f"{ngcd // 1_000}{pandas_offset_by_version('us')}"

    return _replace_nan_with_na(data, freq=infer_freq)


def dedup_index(
    idx: list[str], fmt: Any | None = None, ignore_first: bool = True
) -> Index:
    """
    Remove duplicate values in list.

    Parameters
    ----------
    idx
        List of strings.
    fmt
        A string format that receives two arguments: name and a counter. By
        default: fmt='%s.%03d'
    ignore_first : bool
        Disable/enable postfixing of first element.

    Returns
    -------
    dedup_index
        A pandas index with duplicate values removed.
    """
    idx = pd.Series(idx)
    duplicates = idx[idx.duplicated()].unique()
    fmt = "%s.%03d" if fmt is None else fmt
    for name in duplicates:
        dups = idx == name
        ret = [
            fmt % (name, i) if (i != 0 or not ignore_first) else name
            for i in range(dups.sum())
        ]
        idx.loc[dups] = ret
    return pd.Index(idx)


@validate_call
def renamer(column_names: str, suffix: str | None = "") -> str:
    """
    Print the suffix into the third ":" separated field of the header.

    Parameters
    ----------
    column_names
        The location of the time series.
    suffix
        The suffix to be added to the location.

    Returns
    -------
    renamer
        The new location with the suffix added.
    """
    if suffix is None:
        suffix = ""
    words = column_names.split(":")

    if len(words) == 1:
        words.extend(("", suffix))
    elif len(words) == 2:
        words.append(suffix)
    elif len(words) == 3 and suffix:
        words[2] = f"{words[2]}_{suffix}" if words[2] else suffix

    return ":".join(words)


# Utility
def print_input(
    iftrue: bool,
    intds: DataFrame,
    output: DataFrame,
    suffix: str = "",
    date_format: str | None = None,
    float_format: str = "g",
    tablefmt: str = "csv",
    showindex: str = "never",
):
    """
    Print the input time series also.

    Parameters
    ----------
    iftrue
        If true, print the input time series also.
    intds
        The input time series.
    output
        The output time series.
    suffix
        The suffix to be added to the column names.
    date_format
        The date format to be used.
    float_format
        The float format to be used.
    tablefmt
        The table format to be used.
    showindex
        Include the index.
    """
    return printiso(
        return_input(iftrue, intds, output, suffix=suffix),
        date_format=date_format,
        float_format=float_format,
        tablefmt=tablefmt,
        showindex=showindex,
    )


def return_input(
    iftrue: bool | str,
    intds: DataFrame,
    output: DataFrame,
    suffix: str | None = "",
    reverse_index: bool = False,
    output_names: list | None = None,
) -> DataFrame:
    """
    Return the input time series also with the output dataframe.

    Parameters
    ----------
    iftrue
        If true, print the input time series also.
    intds
        The input time series.
    output
        The output time series.
    suffix
        The suffix to be added to the column names.
    reverse_index
        Reverse the index.
    output_names
        The names of the output columns.

    Returns
    -------
    return_input
        The input time series also with the output dataframe.
    """

    if output_names is None:
        output_names = []
    output.columns = output_names or [renamer(i, suffix) for i in output.columns]

    if iftrue:
        return memory_optimize(
            intds.join(output, lsuffix="_1", rsuffix="_2", how="outer")
        )

    if reverse_index:
        return memory_optimize(output.iloc[::-1])

    return memory_optimize(output)


def _apply_across_columns(func, xtsd, **kwds):
    """Apply a function to each column in turn."""

    for col in xtsd.columns:
        xtsd[col] = func(xtsd[col], **kwds)

    return xtsd


def _printiso(
    tsd: DataFrame,
    date_format: Any | None = None,
    sep: str = ",",
    float_format: str = "g",
    showindex: str | bool = True,
    headers: str = "keys",
    tablefmt: str | None = "csv",
    rename_index: bool = True,
) -> None:
    """Print data.  If time series data, print in ISO format."""
    showindex = {"always": True, "never": False, True: True, False: False}[showindex]

    if isinstance(tsd, (pd.DataFrame, pd.Series)):
        if isinstance(tsd, pd.Series):
            tsd = pd.DataFrame(tsd)

        if tsd.columns.empty:
            tsd = pd.DataFrame(index=tsd.index)

        if rename_index and (
            (not tsd.index.name) or ("Datetime" not in tsd.index.name)
        ):
            tsd.index.name = "UniqueID"

            if isinstance(tsd.index, pd.DatetimeIndex):
                timezone = tsd.index.tz
                tsd.index.name = f"Datetime:{timezone}" if timezone else "Datetime"
            if isinstance(tsd.index, pd.PeriodIndex):
                tsd.index.name = "Period"

    elif isinstance(tsd, (int, float, tuple, np.ndarray)):
        tablefmt = None

    ntablefmt = None

    if tablefmt in ("csv", "tsv", "csv_nos", "tsv_nos"):
        sep = {"csv": ",", "tsv": "\t", "csv_nos": ",", "tsv_nos": "\t"}[tablefmt]

        if isinstance(tsd, pd.DataFrame):
            try:
                tsd.to_csv(
                    sys.stdout,
                    float_format=f"%{float_format}",
                    date_format=date_format,
                    sep=sep,
                    index=showindex,
                )
                return
            except OSError:
                return
        else:
            ntablefmt = simple_separated_format(sep)

    if tablefmt is None:
        print(str(list(tsd))[1:-1])
        return

    if ntablefmt is None:
        all_table = tb(
            tsd,
            tablefmt=tablefmt,
            showindex=showindex,
            headers=headers,
            floatfmt=float_format,
        )
    else:
        all_table = tb(
            tsd,
            tablefmt=ntablefmt,
            showindex=showindex,
            headers=headers,
            floatfmt=float_format,
        )

    if tablefmt in ("csv_nos", "tsv_nos"):
        print(re.sub(r" *, *", ",", all_table))
    else:
        print(all_table)


# Make _printiso public.  Keep both around until convert all toolboxes.
printiso = _printiso


def open_local(filein: str) -> TextIOWrapper:
    """
    Open the given input file.

    It can decode various formats too, such as gzip and bz2.
    """
    base, ext = os.path.splitext(os.path.basename(filein))

    if ext in (".gz", ".GZ"):
        return gzip.open(filein, "rb"), base

    if ext in (".bz", ".bz2"):
        return bz2.BZ2File(filein, "rb"), base

    return open(filein, encoding="utf-8"), os.path.basename(filein)


def reduce_mem_usage(props):
    """
    Kept here, but was too aggressive in terms of setting the dtype.

    Not used any longer.
    """

    for col in props.columns:
        try:
            if props[col].dtype == object:  # Exclude strings
                continue
        except AttributeError:
            continue

        # make variables for Int, max and min
        mxx = props[col].max()
        mnn = props[col].min()

        # test if column can be converted to an integer
        try:
            asint = props[col].astype(np.int64)
            result = all((props[col] - asint) == 0)
        except ValueError:
            # Want missing values to remain missing so
            # they need to remain float.
            result = False

        if result:
            if mnn >= 0:
                if mxx < np.iinfo(np.uint8).max:
                    props[col] = props[col].astype(np.uint8)
                elif mxx < np.iinfo(np.uint16).max:
                    props[col] = props[col].astype(np.uint16)
                elif mxx < np.iinfo(np.uint32).max:
                    props[col] = props[col].astype(np.uint32)
                else:
                    props[col] = props[col].astype(np.uint64)
            elif mnn > np.iinfo(np.int8).min and mxx < np.iinfo(np.int8).max:
                props[col] = props[col].astype(np.int8)
            elif mnn > np.iinfo(np.int16).min and mxx < np.iinfo(np.int16).max:
                props[col] = props[col].astype(np.int16)
            elif mnn > np.iinfo(np.int32).min and mxx < np.iinfo(np.int32).max:
                props[col] = props[col].astype(np.int32)
            elif mnn > np.iinfo(np.int64).min and mxx < np.iinfo(np.int64).max:
                props[col] = props[col].astype(np.int64)

    return props


def memory_optimize(tsd: DataFrame) -> DataFrame:
    """
    Convert all columns to known types.

    "convert_dtypes" replaced some code here such that the
    "memory_optimize" function might go away.  Kept in case want to add
    additional optimizations.
    """
    tsd.index = pd.Index(tsd.index, dtype=None)
    tsd = tsd.convert_dtypes()
    with suppress(TypeError, ValueError):
        # TypeError: Not datetime like index
        # ValueError: Less than three rows
        tsd.index.freq = pd.infer_freq(tsd.index)
    return tsd


def is_valid_url(url: bytes | str, qualifying: Any | None = None) -> bool:
    """Return whether "url" is valid."""
    min_attributes = ("scheme", "netloc")
    qualifying = min_attributes if qualifying is None else qualifying
    token = urlparse(url)

    return all(getattr(token, qualifying_attr) for qualifying_attr in qualifying)


def _handle_wdm_file(fname, **kwds):
    """
    Handle WDM file reading.

    Parameters
    ----------
    fname : str
        File path
    **kwds
        Additional keyword arguments.  Must include key "args" containing a list
        of DSN numbers. Also receives defaultkwds and per_file_dict (not used).

    Returns
    -------
    pd.DataFrame
        Concatenated DataFrame with all DSN data
    """
    args = kwds.pop("args")
    nres = []
    for par in args:
        nres.extend(wdm(fname, npar) for npar in range_to_numlist(str(par)))
    return pd.concat(nres, axis="columns", sort=False)


def _handle_hbn_file(fname, **kwds):
    """
    Handle HBN file reading.

    Parameters
    ----------
    fname : str
        File path
    **kwds
        Additional keyword arguments.  Must include key "args" containing a list
        with interval and labels. Also receives defaultkwds and per_file_dict (not used).

    Returns
    -------
    pd.DataFrame
        HBN data as DataFrame
    """
    args = kwds.pop("args")
    res = pd.DataFrame()
    interval, *labels = args
    return res.join(hbn(fname, interval, labels), how="outer")


def _handle_hdf5_file(fname, **kwds):
    """
    Handle HDF5 file reading.

    Parameters
    ----------
    fname : str
        File path
    **kwds
        Additional keyword arguments.  Must include key "args" containing a list
        with interval and labels. Also receives defaultkwds and per_file_dict (not used).

    Returns
    -------
    pd.DataFrame
        HDF5 data as DataFrame
    """
    args = kwds.pop("args")
    res = pd.DataFrame()
    interval, *labels = args
    return res.join(hdf5(fname, interval, labels), how="outer")


def _handle_plotgen_file(fname, **kwds):
    """
    Handle PLOTGEN file reading.

    Parameters
    ----------
    fname : str
        File path
    **kwds
        Keyword arguments. defaultkwds and per_file_dict are ignored.

    Returns
    -------
    pd.DataFrame
        PLOTGEN data as DataFrame
    """
    return plotgen(fname)


def _handle_excel_file(fname, **kwds):
    """
    Handle Excel file reading.

    Parameters
    ----------
    fname : str
        File path
    **kwds
        Additional keyword arguments including:
        - args: Sheet names
        - defaultkwds: Default parameters for pd.read_excel
        - per_file_dict: Per-file overrides to defaultkwds

    Returns
    -------
    pd.DataFrame
        Excel data as DataFrame
    """
    args = kwds["args"]
    final_kwds = kwds["defaultkwds"].copy()
    final_kwds.pop("sep", None)
    final_kwds.pop("skipinitialspace", None)
    final_kwds.update(kwds["per_file_dict"])
    if args and "sheet_name" in final_kwds:
        raise ValueError(
            "Specify Excel sheets either as selectors or sheet_name, not both"
        )
    if args:
        final_kwds["sheet_name"] = make_list(args)
    res = pd.read_excel(fname, **final_kwds)

    if isinstance(res, dict):
        res = pd.concat(res, axis="columns", sort=False)
        # Collapse columns MultiIndex
        flat_index = res.columns.to_flat_index()
        flat_index = ["_".join((str(i[0]), str(i[1]))) for i in flat_index]
        res.columns = flat_index

    return res


# File type handler registry
FILE_TYPE_HANDLERS = {
    ".wdm": _handle_wdm_file,
    ".hbn": _handle_hbn_file,
    (".h5", ".hdf5"): _handle_hdf5_file,
    ".plt": _handle_plotgen_file,
    (".xls", ".xlsx", ".xlsm", ".xlsb", ".odf", ".ods", ".odt"): _handle_excel_file,
}


def _get_file_handler(ext):
    """
    Get the appropriate handler for a file extension.

    Parameters
    ----------
    ext : str
        File extension (lowercase)

    Returns
    -------
    callable or None
        Handler function or None if no handler found
    """
    return next(
        (
            handler
            for file_types, handler in FILE_TYPE_HANDLERS.items()
            if ext
            in (file_types if isinstance(file_types, tuple) else (file_types,))
        ),
        None,
    )


@validate_call
def read_iso_ts(
    *inindat,
    dropna: Literal["no", "any", "all"] | None = None,
    extended_columns: bool = False,
    index_type: Literal["datetime", "number"] = "datetime",
    **kwds,
) -> pd.DataFrame:
    """
    Read time-series data from various file formats.

    Parameters
    ----------
    *inindat
        Input sources. CSV and Excel sources may include dictionaries of
        pandas reader options, which override the shared defaults in **kwds.
    dropna
        If "no", do not drop any rows.  If "any", drop rows with any
        missing values.  If "all", drop rows with all missing values.
    extended_columns
        If True, then the first row of the input data is a list of
        column names.  If False, then the first row of the input data
        is a list of column numbers.
    index_type
        If "datetime", then the index is a datetime index.  If
        "number", then the index is a number index.
    **kwds
        Pandas read_csv/read_excel keyword arguments to use as defaults for all
        files. These are overridden by per-file keyword arguments specified in
        *inindat. CSV-only sep and skipinitialspace defaults are not passed to
        Excel. See pandas.read_csv and pandas.read_excel documentation.

    Returns
    -------
    df: DataFrame
        Returns a DataFrame.

    Notes
    -----
    The following tables shows the various ways to specify the input data.

    +------------------------+------------------------------+-------------------------------------------+
    | CLI                    | API                          | Returned DataFrame                        |
    +========================+==============================+===========================================+
    | "-"                    | ["-"]                        | all columns from standard input           |
    +------------------------+------------------------------+-------------------------------------------+
    | "-,1,2,Value"          | ["-", 1, 2, "Value"]         | extract first and second data columns and |
    |                        |                              | the column names "Value" from standard    |
    |                        |                              | input                                     |
    +------------------------+------------------------------+-------------------------------------------+
    | "fn.csv,skiprows=4"    | ["fn.csv", {"skiprows":4}]   | all columns from "fn.csv" skipping the    |
    |                        |                              | first 4 rows; dictionary can hold any     |
    |                        |                              | keyword used by pandas read_csv           |
    +------------------------+------------------------------+-------------------------------------------+
    | "fn.csv,1,4,Val"       | ["fn.csv", 1, 4, "Val"]      | extract first and fourth data columns and |
    |                        |                              | column named "Val" from fn.csv            |
    +------------------------+------------------------------+-------------------------------------------+
    | "fn.wdm,1002,20000"    | ["fn.wdm", 1002, 20000]      | WDM files MUST have at least one DSN.     |
    |                        |                              | Extract each DSN time series from         |
    |                        |                              | "fn.wdm"                                  |
    +------------------------+------------------------------+-------------------------------------------+
    | ("fn.csv,Val1,Q,4",    | [["fn.csv", "Val1", "Q", 4], | multiple sources: extract columns fn.csv  |
    | "fn.wdm,101,201")      | ["fn.wdm", 101, 201]]        | from extract DSNs from fn.wdm             |
    +------------------------+------------------------------+-------------------------------------------+
    |                        | dataframe                    | dataframe                                 |
    +------------------------+------------------------------+-------------------------------------------+
    |                        | series                       | dataframe                                 |
    +------------------------+------------------------------+-------------------------------------------+

    File Type Support
    ~~~~~~~~~~~~~~~~~
    - **CSV/Text Files** (.csv, .txt): Standard comma or custom separator
    - **Excel Files** (.xls, .xlsx, .xlsm, .xlsb, .odf, .ods, .odt):
      Multiple sheets supported, converted to DataFrame
    - **WDM Files** (.wdm): Requires DSN (data set number) specification,
      multiple DSNs extracted into separate columns
    - **HBN Files** (.hbn): Requires interval specification
      (yearly, monthly, daily)
    - **HDF5 Files** (.h5, .hdf5): Requires interval specification
    - **PLOTGEN Files** (.plt): Direct conversion to DataFrame

    Column Selection Idiom
    ~~~~~~~~~~~~~~~~~~~~~~
    - ``["filename.csv"]`` - All columns from single source
    - ``["filename.csv", 1, 2, "ColName"]`` - Specific columns (1st, 2nd data
      columns and column named "ColName") from single source
    - ``[["file1.csv", 1], "file2.csv"]`` - Multi-source: columns 1 from
      file1, all columns from file2
    - ``[[series1], [series2]]`` - Combine Series by their index; duplicate
      column names receive a suffix.
    - Supports both list and tuple formats for all variations

    """
    clean = kwds.pop("clean", False)

    if not inindat:
        inindat = "-"

    # Would want this to be more generic...
    na_values = []
    for spc in NA_VALUE_SPACES_RANGE:
        spcs = " " * spc
        na_values.extend([spcs, f"{spcs}nan"])

    defaultkwds = {
        "header": 0,
        "index_col": 0,
        "parse_dates": index_type != "number",
        "keep_default_na": True,
        "na_values": na_values,
    }
    defaultkwds.update(kwds)

    fstr = "{0}.{1}" if extended_columns else "{1}"

    if (
        isinstance(inindat[0], (tuple, list, pd.DataFrame, pd.Series))
        and len(inindat) == 1
    ):
        inindat = inindat[0]

    lresult_list = []
    zones = set()
    result = pd.DataFrame()

    # API convention for multiple sources:
    # ["file1.csv", "file2.csv"] -> all columns from both files
    # [["file1.csv", 4, 7], "file2.csv"] -> columns 4,7 from file1, all from file2
    # Same works for tuples: ("file1.csv", "file2.csv"), etc.
    #
    # If inindat is a list/tuple that starts with a list/tuple, it's already in the
    # multi-source format. Otherwise, it's a single source that may need wrapping
    # only if it contains multiple filename strings (not mixed with column selectors).
    if _should_wrap_as_single_source(inindat):
        inindat = [inindat]

    sources = make_list(inindat, sep=" ", flat=False)

    stdin_df = pd.DataFrame()
    for source_index, source in enumerate(sources):
        res = pd.DataFrame()
        if isinstance(source, str):
            parameters = re.split(r",(?![^\[]*\])", source)
        elif isinstance(source, (list, tuple)):
            parameters = list(source)
        else:
            parameters = make_list(source)

        if isinstance(parameters, (list, tuple)) and parameters:
            parameters = list(parameters)  # Convert tuple to list if needed
            fname = parameters.pop(0)
        else:
            fname = parameters
            parameters = []

        # Python API
        if isinstance(fname, pd.DataFrame):
            res = fname[parameters] if parameters else fname
        elif isinstance(fname, pd.Series):
            res = fname.to_frame()
            if parameters:
                res = res[parameters]
            if fname.name is None:
                res.columns = ["0"]
        elif isinstance(fname, dict):
            res = pd.DataFrame(inindat)
        elif isinstance(fname, (tuple, list, float, int)):
            res = pd.DataFrame({f"values{source_index}": fname}, index=[0])

        per_file_kwds = {}
        if res.empty and not isinstance(fname, (pd.DataFrame, pd.Series)):
            args = []
            for parameter in parameters:
                if isinstance(parameter, dict):
                    per_file_kwds.update(parameter)
                elif isinstance(parameter, str) and "=" in parameter:
                    key, value = parameter.split("=", 1)
                    per_file_kwds[key] = literal_eval(value)
                else:
                    args.append(str(parameter))

            # Command line API
            # Uses hspf_reader or pd.read_* functions.
            fpi = None

            if fname in ("-", b"-"):
                # if from stdin format must be the toolbox_utils standard
                # pandas read_csv supports file like objects

                fpi = sys.stdin
            elif isinstance(fname, (StringIO, BytesIO)):
                fpi = fname
            elif os.path.exists(str(fname)):
                # a local file
                # Read all wdm, hdf5, and, xls* files here
                fpi = fname
                _, ext = os.path.splitext(fname)

                # Try to use a file type handler
                handler = _get_file_handler(ext)
                if handler:
                    res = handler(
                        fname,
                        args=args,
                        defaultkwds=defaultkwds,
                        per_file_dict=per_file_kwds,
                    )

            elif is_valid_url(str(fname)):
                # a url?
                fpi = fname
            elif isinstance(fname, bytes):
                # Python API

                if b"\n" in fname or b"\r" in fname:
                    fpi = BytesIO(fname)
                else:
                    args.insert(0, fname)
                    fname = "-"
                    fpi = sys.stdin
            elif isinstance(fname, str):
                # Python API

                if "\n" in fname or "\r" in fname:
                    fpi = StringIO(fname)
                else:
                    args.insert(0, fname)
                    fpi = sys.stdin
                    fname = "-"
            else:
                # Maybe fname and args are actual column names of standard
                # input.
                args.insert(0, fname)
                fname = "-"
                fpi = sys.stdin

        if res.empty and not isinstance(fname, (pd.DataFrame, pd.Series)):
            if fname == "-" and not stdin_df.empty:
                res = stdin_df
            else:
                newkwds = {"engine": "python", "skipinitialspace": True}
                newkwds.update(defaultkwds)
                newkwds.update(per_file_kwds)
                res = pd.read_csv(fpi, **newkwds)

            if fname == "-" and stdin_df.empty:
                stdin_df = res
            res = _pick(res, args)

        lresult_list.append(res)
        with suppress(AttributeError):
            zones.add(res.index.tzinfo)

    first = []
    second = []
    rest = []

    for col in res.columns:
        words = [i.strip() for i in str(col).split(":")]

        first.append(fstr.format(fname, words[0].strip()))

        if len(words) > 1:
            second.append([words[1]])
        else:
            second.append([])

        if len(words) > 2:
            rest.append(words[2:])
        else:
            rest.append([])
    first = [[i.strip()] for i in dedup_index(first)]
    res.columns = [":".join(i + j + k) for i, j, k in zip(first, second, rest)]

    res = memory_optimize(res)

    if res.index.inferred_type == "datetime64":
        try:
            words = res.index.name.split(":")
        except AttributeError:
            words = []

        if len(words) > 1:
            with suppress(TypeError):
                res.index = res.index.tz_localize(words[1])
            res.index.name = f"Datetime:{words[1]}"
        else:
            res.index.name = "Datetime"
    else:
        with suppress(KeyError):
            res.set_index(0, inplace=True)

    if dropna in ("any", "all"):
        res.dropna(how=dropna, inplace=True)

    if len(lresult_list) > 1:
        epoch = pd.to_datetime("2000-01-01")
        moffset = epoch + to_offset(pandas_offset_by_version("YE"))
        offset_set = set()

        for res in lresult_list:
            if res.index.inferred_type != "datetime64":
                continue

            if len(zones) != 1:
                with suppress(TypeError, AttributeError):
                    res.index = res.index.tz_convert(None)

            # Remove duplicate times if hourly and daylight savings.

            if clean is True:
                res = res.sort_index()
                res = res[~res.index.duplicated()]

            res = asbestfreq(res)

            if res.index.inferred_freq is not None and moffset > epoch + to_offset(
                res.index.inferred_freq
            ):
                moffset = epoch + to_offset(res.index.inferred_freq)
                offset_set.add(moffset)

        result = pd.DataFrame()

        for counter, lres in enumerate(lresult_list):
            lcounter = "_r" if counter < 2 else f"_r{counter}"
            if len(offset_set) < 2:
                result = result.join(lres, how="outer", rsuffix=f"{lcounter}")
            else:
                result = result.join(
                    lres.asfreq(moffset - epoch), how="outer", rsuffix=f"{lcounter}"
                )
    else:
        result = lresult_list[0]

    result.sort_index(inplace=True)
    result = result.convert_dtypes()
    return _replace_nan_with_na(result)


@validate_call
def range_to_numlist(rangestr: str | int | list) -> list:
    """
    Convert a range string to a list of numbers.

    Parameters
    ----------
    rangestr
        A string containing a range of numbers.  The range can be a single
        number, a range of numbers separated by a colon, or a list of
        ranges separated by a plus sign.  Examples: "1", "1:4",
        "1:4+16:22".

    Returns
    -------
    range_to_numlist
        A list of numbers.
    """
    if isinstance(rangestr, int):
        return [rangestr]

    numlist = []
    subranges = make_list(rangestr, sep="+")

    for sub in subranges:
        slices = make_list(sub, sep=":")
        for tst in slices:
            if not isinstance(tst, int):
                raise TypeError(
                    error_wrapper(
                        f"""Invalid range specification in '{sub}' of the
                        '{rangestr}'.  The value {tst} is not an integer.
                        """
                    )
                )
        if len(slices) == 1:
            num = slices[0]
            numlist.append(num)
        elif len(slices) in {2, 3}:
            rstart = slices[0]
            rend = slices[1] + 1
            if rstart >= rend:
                raise ValueError(
                    error_wrapper(
                        f"""Invalid range specification in '{sub}' of the
                        '{rangestr}'.  The start value of {rstart} is
                        greater than or equal to the end value of {rend - 1}.
                        """
                    )
                )
            step = 1 if len(slices) == 2 else slices[2]
            numlist.extend(range(rstart, rend, step))
        else:
            raise ValueError(
                error_wrapper(
                    f"""Invalid range specification in '{sub}' of the
                    '{rangestr}'. The correct syntax is one or more integers or
                    colon-delimited range groups such as "99", "1:2", or
                    "101:120", with multiple groups connected by "+" signs.
                    Example: "1:4+16:22+30"
                    """
                )
            )

    return numlist
