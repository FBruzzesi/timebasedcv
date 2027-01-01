from __future__ import annotations

import subprocess
import sys
from datetime import date, datetime, timedelta, timezone
from typing import TYPE_CHECKING
from zoneinfo import ZoneInfo

import narwhals.stable.v2 as nw
import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pytest

from timebasedcv.utils._backends import (
    filter_array,
    period_mask,
    to_boundary,
    to_utc,
    wrap_array,
    wrap_time_series,
)

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from timebasedcv._typing import (
        IntoArray,
        IntoTimeSeries,
        MaskIndexable,
        NarwhalsArray,
        TimeComparable,
    )

SIZE = 10
arr = np.arange(SIZE)
valid_mask = arr % 2 == 0
expected = np.array([v for v in range(SIZE) if v % 2 == 0])

# There are `SIZE` values, so this array and `arr` can be in one dataframe. The annotation is necessary, because the
# type checkers do not find the dtype of `np.arange` with `datetime` bounds.
timestamps: NDArray[np.datetime64] = np.arange(
    datetime(2023, 1, 1), datetime(2023, 1, 1) + timedelta(days=SIZE), timedelta(days=1)
)


@pytest.mark.parametrize(
    ("native", "expected_native"),
    [
        (arr, expected),
        (pd.Series(data=arr), pd.Series(data=expected)),  # pandas series
        (
            pd.DataFrame(data={"a": arr, "b": arr}),
            pd.DataFrame(data={"a": expected, "b": expected}),
        ),  # pandas dataframe
        (
            pl.Series(values=arr),
            pl.Series(values=expected),
        ),  # polars series
        (
            pl.DataFrame(data={"a": arr, "b": arr}),
            pl.DataFrame(data={"a": expected, "b": expected}),
        ),  # polars dataframe
        (
            # Use `.tolist()`, because the docs of `pa.table` do not say that it accepts numpy arrays as
            # values. Also, `pa.array` has no types in `pyarrow-stubs`.
            pa.table({"a": arr.tolist(), "b": arr.tolist()}),
            pa.table({"a": expected.tolist(), "b": expected.tolist()}),
        ),  # pyarrow table
    ],
)
def test_filter_array_preserves_backend(native: IntoArray, expected_native: IntoArray) -> None:
    """Tests that `filter_array` selects the correct rows and returns the original type."""
    result = filter_array(wrap_array(native), valid_mask)

    assert type(result) is type(native), f"Expected {type(native)}, got {type(result)}"

    if isinstance(result, pa.Table):
        assert isinstance(expected_native, pa.Table)
        assert result.equals(expected_native)
    else:
        assert np.array_equal(np.asarray(result), np.asarray(expected_native))


@pytest.mark.parametrize(
    ("native", "is_wrapped"),
    [
        (arr, False),  # numpy arrays do not change
        (pd.Series(data=arr), True),
        (pd.DataFrame(data={"a": arr}), True),
        (pl.Series(values=arr), True),
        (pl.DataFrame(data={"a": arr}), True),
        (pa.table({"a": arr.tolist()}), True),
    ],
)
def test_wrap_array(native: IntoArray, is_wrapped: bool) -> None:  # noqa: FBT001
    """Tests that `wrap_array` wraps the types that narwhals supports, and does not change other types."""
    result = wrap_array(native)

    assert isinstance(result, (nw.DataFrame, nw.Series)) is is_wrapped

    if not is_wrapped:
        assert result is native


@pytest.mark.parametrize(
    ("native", "is_wrapped"),
    [
        (arr, False),  # numpy arrays do not change
        (pd.Series(data=arr), True),
        (pl.Series(values=arr), True),
        (pa.chunked_array([arr.tolist()]), True),
    ],
)
def test_wrap_time_series(native: IntoTimeSeries, is_wrapped: bool) -> None:  # noqa: FBT001
    """Tests that `wrap_time_series` wraps the types that narwhals supports, and does not change other types."""
    result: object = wrap_time_series(native)

    assert isinstance(result, nw.Series) is is_wrapped

    if not is_wrapped:
        assert result is native


def test_backends_satisfy_the_protocols() -> None:
    """Check the signatures of the protocols with type checkers.

    The wrappers use `isinstance`, which checks only the names of the members. With these annotations, the type checkers
    fail if narwhals or numpy changes a signature.

    `dask.array.Array` is not here, because its types do not agree with the protocol. Its `shape` is
    `tuple[int | float, ...]`, with NaN for an unknown chunk size.
    """
    frame = nw.from_dict({"a": arr, "ts": timestamps}, backend="pandas")
    nw_frame: NarwhalsArray = frame
    nw_series: NarwhalsArray = frame["a"]
    nw_timestamps: TimeComparable = frame["ts"]

    # The type that the wrapper does not change.
    np_array: MaskIndexable = arr
    np_timestamps: TimeComparable = timestamps

    assert isinstance(nw_frame.to_native(), pd.DataFrame)
    assert isinstance(nw_series.to_native(), pd.Series)
    assert nw_timestamps.shape == (len(timestamps),)
    assert np_array.shape == (SIZE,)
    assert np_timestamps.shape == (len(timestamps),)


@pytest.mark.parametrize(
    "value",
    [
        datetime(2023, 1, 1),
        date(2023, 1, 1),
        pd.Timestamp(2023, 1, 1),
    ],
)
def test_to_boundary_passes_through_date_like(value: date) -> None:
    """Tests that `to_boundary` does not change dates."""
    assert to_boundary(value) is value


@pytest.mark.parametrize("value", [np.datetime64("NaT", "ns"), pd.NaT, "2023-01-01", 1, None])
def test_to_boundary_rejects_non_date_like(value: object) -> None:
    """Tests that `to_boundary` rejects values that are not dates."""
    with pytest.raises(TypeError, match="Cannot infer a time boundary from a"):
        to_boundary(value)


@pytest.mark.parametrize("unit", ["D", "s", "us", "ns"])
def test_to_boundary_converts_datetime64(unit: str) -> None:
    """Tests that a `numpy.datetime64` becomes a `datetime`, for each time unit."""
    assert to_boundary(np.datetime64("2023-01-01").astype(f"datetime64[{unit}]")) == datetime(2023, 1, 1)


@pytest.mark.parametrize(
    ("value", "expected_utc"),
    [
        (datetime(2023, 3, 26, 2, 30), datetime(2023, 3, 26, 1, 30)),  # This local time does not exist.
        (datetime(2023, 10, 29, 2, 30, fold=0), datetime(2023, 10, 29, 0, 30)),
        (datetime(2023, 10, 29, 2, 30, fold=1), datetime(2023, 10, 29, 1, 30)),
    ],
)
def test_to_utc_clock_change(value: datetime, expected_utc: datetime) -> None:
    """Tests the conversion of local times that do not exist, or that occur two times."""
    result = to_utc(value.replace(tzinfo=ZoneInfo("Europe/Rome")))

    assert result.tzinfo is timezone.utc
    assert result.replace(tzinfo=None) == expected_utc


@pytest.mark.parametrize("value", [date(2023, 1, 1), datetime(2023, 1, 1), pd.Timestamp(2023, 1, 1)])
def test_to_utc_without_time_zone(value: date) -> None:
    """Tests that a value without a time zone does not change."""
    assert to_utc(value) is value


def test_to_utc_keeps_timestamp() -> None:
    """Tests that a `pandas.Timestamp` keeps its type and its nanoseconds."""
    result = to_utc(pd.Timestamp("2023-01-01 01:00:00.000000001", tz="Europe/Rome"))

    assert type(result) is pd.Timestamp
    assert result == pd.Timestamp("2023-01-01 00:00:00.000000001", tz="UTC")
    assert result.nanosecond == 1


def test_period_mask_keeps_nanoseconds() -> None:
    """Tests that `pd.Timestamp` bounds keep their nanoseconds."""
    start = pd.Timestamp("2023-01-01 00:00:00.000000001")
    values = np.array([start.value - 1, start.value, start.value + 1]).astype("datetime64[ns]")

    assert np.array_equal(np.asarray(period_mask(values, start, pd.Timestamp(2023, 1, 2))), [False, True, True])


def test_period_mask_rejects_timezone_aware_bounds() -> None:
    """Tests that bounds with a time zone cause an error, and do not become UTC."""
    start = datetime(2023, 1, 1, tzinfo=timezone.utc)

    with pytest.raises(TypeError, match="timezone-aware"):
        period_mask(timestamps, start, start + timedelta(days=1))


def test_wrappers_reject_unsupported_objects() -> None:
    """Tests that objects that `split` does not support cause a clear error."""
    with pytest.raises(TypeError, match="Cannot split an object of type `list`"):
        wrap_array([1, 2, 3])

    with pytest.raises(TypeError, match="Cannot split an object of type `ndarray`"):
        wrap_array(np.array(0))

    with pytest.raises(TypeError, match="Cannot use an object of type `list` as time series"):
        wrap_time_series([1, 2, 3])


def test_split_without_numpy() -> None:
    """Tests `split` with polars when numpy is not available. It uses a subprocess, because the tests import numpy."""
    code = """
import sys
sys.modules["numpy"] = None  # Makes `import numpy` raise `ImportError`.

from datetime import date
import polars as pl
from timebasedcv import TimeBasedSplit

df = pl.DataFrame({"t": pl.date_range(date(2023, 1, 1), date(2023, 1, 10), eager=True), "a": range(10)})
cv = TimeBasedSplit(frequency="days", train_size=4, forecast_horizon=2)
splits = [[array["a"].to_list() for array in split] for split in cv.split(df, time_series=df["t"])]
assert splits == [[[0, 1, 2, 3], [4, 5]], [[2, 3, 4, 5], [6, 7]], [[4, 5, 6, 7], [8, 9]]], splits

try:
    cv.n_splits_of(time_series=df["a"])
except TypeError as error:
    assert "Cannot infer a time boundary" in str(error)
else:
    raise AssertionError
"""
    subprocess.run([sys.executable, "-c", code], check=True)  # noqa: S603
