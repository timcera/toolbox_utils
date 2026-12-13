# Third party imports
import pandas as pd
import pytest

# First party imports
from toolbox_utils import tsutils


@pytest.fixture(scope="module")
def single_source_ref():
    """Reference DataFrame for single source tests."""
    return pd.read_csv("tests/data_period.daily.csv", index_col=0, parse_dates=True)


@pytest.fixture(scope="module")
def multiple_sources_ref():
    """Reference DataFrame for multiple sources tests."""
    ref = pd.read_csv("tests/data_period.daily.csv", index_col=0, parse_dates=True)
    ref = pd.concat([ref, ref], axis="columns")
    ref.columns = ["RCHRES_14_ROVOL", "RCHRES_14_ROVOL_r"]
    return ref


def test_int_returns():
    a = tsutils.common_kwds(1)
    assert a.iloc[0, 0] == 1


def test_float_returns():
    a = tsutils.common_kwds(1.1)
    assert a.iloc[0, 0] == 1.1


def test_read_csv_returns_cli():
    a = tsutils.common_kwds(input_tsd="tests/data_period.daily.csv,1")
    ref = pd.read_csv("tests/data_period.daily.csv", index_col=0, parse_dates=True)
    pd.testing.assert_frame_equal(a, ref, check_freq=False, check_dtype=False)


def test_input_tsd_api():
    a = tsutils.common_kwds(input_tsd=pd.DataFrame({"A": [1, 2, 3], "B": [4, 5, 6]}))
    ref = pd.DataFrame({"A": [1, 2, 3], "B": [4, 5, 6]})
    ref.index.name = "UniqueID"
    pd.testing.assert_frame_equal(a, ref, check_freq=False, check_dtype=False)


def test_stacked():
    a = tsutils.common_kwds(input_tsd="tests/data_stacked.csv")
    ref = pd.read_csv("tests/data_stacked.csv", index_col=0, parse_dates=True)
    ref = ref.sort_index()
    ref.index.name = "Datetime"
    pd.testing.assert_frame_equal(a, ref, check_dtype=False, check_freq=False)


@pytest.mark.parametrize(
    "dates",
    [
        {"start_date": "2000-01-02"},
        {"end_date": "2000-01-02"},
        {"start_date": "2000-01-02", "end_date": "2000-01-02"},
        {"start_date": "2000-02-01"},
    ],
)
def test_stacked_date_filter(dates):
    a = tsutils.common_kwds(input_tsd="tests/data_stacked.csv", **dates)
    ref = pd.read_csv("tests/data_stacked.csv", index_col=0, parse_dates=True)
    ref = ref.sort_index().loc[dates.get("start_date") : dates.get("end_date")]
    ref.index.name = "Datetime"
    pd.testing.assert_frame_equal(a, ref, check_dtype=False, check_freq=False)


def test_stacked_explicit_frequency_fails():
    with pytest.raises(ValueError, match="duplicate"):
        tsutils.common_kwds(input_tsd="tests/data_stacked.csv", force_freq="D")


def test_input_tsd_multiple_dataframes_api():
    a = tsutils.common_kwds(
        input_tsd=[
            [pd.DataFrame({"A": [1, 2, 3], "B": [4, 5, 6]})],
            [pd.DataFrame({"A": [7, 8, 9], "B": [10, 11, 12]})],
        ]
    )
    ref = pd.DataFrame(
        {"A": [1, 2, 3], "B": [4, 5, 6], "A_r": [7, 8, 9], "B_r": [10, 11, 12]}
    )
    ref.index.name = "UniqueID"
    pd.testing.assert_frame_equal(a, ref, check_freq=False, check_dtype=False)


def test_input_tsd_multiple_series_api():
    a = tsutils.common_kwds(
        input_tsd=[
            [pd.Series([1, 2, 3])],
            [pd.Series([10, 11, 12])],
        ]
    )
    a.columns = ["A", "B"]
    ref = pd.DataFrame(
        {"A": [1, 2, 3], "B": [10, 11, 12]}
    )
    ref.index.name = "UniqueID"
    pd.testing.assert_frame_equal(a, ref, check_freq=False, check_dtype=False)


@pytest.mark.parametrize("nested", [False, True])
def test_input_tsd_single_series_api(nested):
    series = pd.Series([1, 2, 3], index=[2, 3, 4], name="flow")
    result = tsutils.common_kwds(input_tsd=[[series]] if nested else series)
    expected = series.to_frame()
    expected.index.name = "UniqueID"
    pd.testing.assert_frame_equal(result, expected, check_dtype=False)


def test_input_tsd_named_series_alignment():
    first = pd.Series([1, 2], index=[0, 1], name="flow")
    second = pd.Series([3, 4], index=[1, 2], name="flow")
    result = tsutils.common_kwds(input_tsd=[[first], [second]])
    expected = pd.DataFrame(
        {"flow": [1, 2, None], "flow_r": [None, 3, 4]},
        index=pd.Index([0, 1, 2], name="UniqueID"),
    )
    pd.testing.assert_frame_equal(result, expected, check_dtype=False)


def test_input_tsd_unnamed_series_columns():
    result = tsutils.common_kwds(
        input_tsd=[[pd.Series([1, 2])], [pd.Series([3, 4])]]
    )
    expected = pd.DataFrame({"0": [1, 2], "0_r": [3, 4]})
    expected.index.name = "UniqueID"
    pd.testing.assert_frame_equal(result, expected, check_dtype=False)


@pytest.mark.parametrize("index", [pd.Index([]), pd.DatetimeIndex([])])
def test_input_tsd_empty_series(index):
    series = pd.Series([], index=index, dtype="float64", name="flow")
    result = tsutils.common_kwds(input_tsd=series)
    expected = series.to_frame()
    expected.index.name = (
        "Datetime" if isinstance(index, pd.DatetimeIndex) else "UniqueID"
    )
    pd.testing.assert_frame_equal(result, expected, check_dtype=False)


def test_input_tsd_multiple_sources_api():
    a = tsutils.common_kwds(
        input_tsd=[
            ["tests/data.wdm", 1],
            ["tests/data_wdm_2.csv"]
        ]
    )
    a.columns = ["data_1", "data_2"]
    ref = tsutils.common_kwds(
        input_tsd=[
            ["tests/data_wdm_1.csv"],
            ["tests/data.wdm", 2],
        ]
    )
    ref.columns = ["data_1", "data_2"]
    pd.testing.assert_frame_equal(a, ref, check_freq=False, check_dtype=False)


@pytest.mark.parametrize(
    "input_tsd,test_id",
    [
        (["tests/data_period.daily.csv", 1], "list"),
        ([["tests/data_period.daily.csv", 1]], "list_list"),
        ([("tests/data_period.daily.csv", 1)], "list_tuple"),
        ((("tests/data_period.daily.csv", 1),), "tuple_tuple"),
        ((["tests/data_period.daily.csv", 1],), "tuple_list"),
    ],
    ids=[
        "list",
        "list_list",
        "list_tuple",
        "tuple_tuple",
        "tuple_list",
    ],
)
def test_read_csv_single_source_formats(input_tsd, test_id, single_source_ref):
    """Test that various tuple/list combinations work for single source."""
    a = tsutils.common_kwds(input_tsd=input_tsd)
    pd.testing.assert_frame_equal(
        a, single_source_ref, check_freq=False, check_dtype=False
    )


@pytest.mark.parametrize(
    "input_tsd",
    [
        pytest.param(
            ["tests/data_period.daily.csv", ["tests/data_period.daily.csv", 1]],
            id="list_list_all_mixed_sources_00",
        ),
        pytest.param(
            [["tests/data_period.daily.csv", 1], "tests/data_period.daily.csv"],
            id="list_list_all_mixed_sources_01",
        ),
        pytest.param(
            [
                ["tests/data_period.daily.csv", 1, "RCHRES_14_ROVOL"],
            ],
            id="list_list_dup_column_name",
        ),
        pytest.param(
            [
                ["tests/data_period.daily.csv", 1, 1],
            ],
            id="list_list_dup_columns",
        ),
        pytest.param(
            [
                ["tests/data_period.daily.csv", "RCHRES_14_ROVOL", "RCHRES_14_ROVOL"],
            ],
            id="list_list_dup_columns",
        ),
        pytest.param(
            [
                ["tests/data_period.daily.csv"],
                ["tests/data_period.daily.csv", 1],
            ],
            id="list_list_all_columns_mix",
        ),
        pytest.param(
            [
                ["tests/data_period.daily.csv", 1],
                ["tests/data_period.daily.csv"],
            ],
            id="list_list_all_columns_mix_rev",
        ),
        pytest.param(
            [
                ["tests/data_period.daily.csv"],
                ["tests/data_period.daily.csv"],
            ],
            id="list_list_all_columns",
        ),
        pytest.param(
            [
                ["tests/data_period.daily.csv", 1],
                ["tests/data_period.daily.csv", 1],
            ],
            id="list_list",
        ),
        pytest.param(
            [
                ("tests/data_period.daily.csv", 1),
                ["tests/data_period.daily.csv", 1],
            ],
            id="list_tuple",
        ),
        pytest.param(
            (
                ("tests/data_period.daily.csv", 1),
                ("tests/data_period.daily.csv", 1),
            ),
            id="tuple_tuple",
        ),
        pytest.param(
            (
                ["tests/data_period.daily.csv", 1],
                ["tests/data_period.daily.csv", 1],
            ),
            id="tuple_list",
        ),
    ],
)
def test_read_csv_multiple_sources_formats(input_tsd, multiple_sources_ref):
    """Test that various tuple/list combinations work for multiple sources."""
    a = tsutils.common_kwds(input_tsd=input_tsd)
    pd.testing.assert_frame_equal(
        a, multiple_sources_ref, check_freq=False, check_dtype=False
    )


def test_per_source_csv_options(tmp_path):
    first = tmp_path / "first.csv"
    second = tmp_path / "second.csv"
    first.write_text("ignored\nDatetime;A;unused\n2000-01-01;1;9\n2000-01-02;2;9\n")
    second.write_text("Datetime,A\n2000-01-01,3\n2000-01-02,4\n")

    result = tsutils.read_iso_ts(
        [
            [first, {"sep": ";", "skiprows": 1, "usecols": [0, 1]}],
            [second, {"sep": ","}],
        ],
        sep="|",
    )
    try:
        expected = pd.DataFrame(
            {"A": [1, 2], "A_r": [3, 4]},
            index=pd.DatetimeIndex(["2000-01-01", "2000-01-02"], name="Datetime").as_unit(
                "ns"
            ),
        )
    except AttributeError:
        # For pandas < 2.0, as_unit is not available
        expected = pd.DataFrame(
            {"A": [1, 2], "A_r": [3, 4]},
            index=pd.DatetimeIndex(["2000-01-01", "2000-01-02"], name="Datetime"),
        )
    pd.testing.assert_frame_equal(result, expected, check_dtype=False, check_freq=False)


def test_excel_source_options(tmp_path):
    path = tmp_path / "data.xlsx"
    data = pd.DataFrame(
        {"Datetime": ["2000-01-01", "2000-01-02"], "A": [1, 2], "B": [3, 4]}
    )
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        data.to_excel(writer, sheet_name="Data", index=False, startrow=1)

    result = tsutils.common_kwds(
        input_tsd=[
            [
                path,
                {
                    "sheet_name": "Data",
                    "header": 1,
                    "usecols": [0, 2],
                    "engine": "openpyxl",
                },
            ]
        ],
        bestfreq=False,
    )
    try:
        expected = pd.DataFrame(
            {"B": [3, 4]},
            index=pd.DatetimeIndex(["2000-01-01", "2000-01-02"], name="Datetime").as_unit(
                "ns"
            ),
        )
    except AttributeError:
        # For pandas < 2.0, as_unit is not available
        expected = pd.DataFrame(
            {"B": [3, 4]},
            index=pd.DatetimeIndex(["2000-01-01", "2000-01-02"], name="Datetime"),
        )
    pd.testing.assert_frame_equal(result, expected, check_dtype=False, check_freq=False)


def test_cli_source_option(tmp_path):
    path = tmp_path / "data.csv"
    path.write_text("ignored\nDatetime,A\n2000-01-01,1\n2000-01-02,2\n")
    result = tsutils.read_iso_ts(f"{path},skiprows=1")
    assert result["A"].tolist() == [1, 2]


def test_csv_names_and_header_options(tmp_path):
    path = tmp_path / "data.csv"
    path.write_text("2000-01-01;1;2\n2000-01-02;3;4\n")
    result = tsutils.read_iso_ts(
        [path, {"header": None, "names": ["date", "A", "B"], "usecols": [0, 2]}],
        sep=";",
    )
    assert result.columns.tolist() == ["B"]
    assert result["B"].tolist() == [2, 4]


def test_excel_invalid_engine_is_not_ignored(tmp_path):
    path = tmp_path / "data.xlsx"
    pd.DataFrame({"A": [1]}).to_excel(path, index=False)
    with pytest.raises(ValueError, match="engine"):
        tsutils.read_iso_ts([path, {"engine": "not-an-engine"}])
