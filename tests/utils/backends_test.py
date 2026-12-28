from __future__ import annotations

import re
from contextlib import nullcontext as does_not_raise
from datetime import date, datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any

import narwhals.stable.v1 as nw
import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pytest

from timebasedcv.utils._backends import (
    default_indexing_method,
    index_array,
    is_between,
    to_boundary,
    wrap_array,
    wrap_time_series,
)

if TYPE_CHECKING:
    from contextlib import AbstractContextManager

    from numpy.typing import NDArray

    from tests.conftest import Backend
    from timebasedcv._typing import (
        BoolMask,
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

invalid_mask = np.zeros(shape=SIZE + 1).astype(bool)

# `SIZE` values, so that it can share a frame with `arr`. Annotated because `np.arange` over `datetime` bounds infers
# an unknown dtype.
timestamps: NDArray[np.datetime64] = np.arange(
    datetime(2023, 1, 1), datetime(2023, 1, 1) + timedelta(days=SIZE), timedelta(days=1)
)


@pytest.mark.parametrize(
    ("array", "mask", "expected_", "context"),
    [
        (arr, valid_mask, expected, does_not_raise()),
        (
            arr,
            invalid_mask,
            expected,
            pytest.raises(ValueError, match=re.escape("Length of arr and mask must be equal.")),
        ),
    ],
)
def test_default_indexing_method(
    array: NDArray[np.int_],
    mask: NDArray[np.bool_],
    expected_: NDArray[np.int_],
    context: AbstractContextManager[object],
) -> None:
    """Tests the default indexing method with a numpy array."""
    with context:
        result = default_indexing_method(array, mask)
        assert np.array_equal(result, expected_)


def _as_mask(backend: Backend) -> nw.Series[Any]:
    """`valid_mask` as a narwhals series, i.e. shaped the way `TimeBasedSplit.split` derives one."""
    return nw.new_series("m", valid_mask, nw.Boolean(), backend=backend)


@pytest.mark.parametrize(
    ("native", "mask", "expected_native"),
    [
        # numpy is not narwhals-native, so both the array and its mask stay raw on this row.
        (arr, valid_mask, expected),
        (pd.Series(data=arr), _as_mask("pandas"), pd.Series(data=expected)),  # pandas series
        (
            pd.DataFrame(data={"a": arr, "b": arr}),
            _as_mask("pandas"),
            pd.DataFrame(data={"a": expected, "b": expected}),
        ),  # pandas dataframe
        (
            pl.Series(values=arr),
            _as_mask("polars"),
            pl.Series(values=expected),
        ),  # polars series
        (
            pl.DataFrame(data={"a": arr, "b": arr}),
            _as_mask("polars"),
            pl.DataFrame(data={"a": expected, "b": expected}),
        ),  # polars dataframe
        (
            # `.tolist()` rather than the raw ndarray: `pa.table` is not documented to accept numpy arrays as
            # values, and `pa.array` is itself untyped in `pyarrow-stubs`.
            pa.table({"a": arr.tolist(), "b": arr.tolist()}),
            _as_mask("pyarrow"),
            pa.table({"a": expected.tolist(), "b": expected.tolist()}),
        ),  # pyarrow table
    ],
)
def test_index_array_preserves_backend(
    native: IntoArray,
    mask: BoolMask,
    expected_native: IntoArray,
) -> None:
    """Tests that `index_array` selects the right rows and hands back the original native type."""
    result = index_array(wrap_array(native), mask)

    assert type(result) is type(native), f"Expected {type(native)}, got {type(result)}"

    if isinstance(result, pa.Table):
        assert isinstance(expected_native, pa.Table)
        assert result.equals(expected_native)
    else:
        assert np.array_equal(np.asarray(result), np.asarray(expected_native))


@pytest.mark.parametrize(
    ("native", "is_wrapped"),
    [
        (arr, False),  # numpy is passed through untouched
        (pd.Series(data=arr), True),
        (pd.DataFrame(data={"a": arr}), True),
        (pl.Series(values=arr), True),
        (pl.DataFrame(data={"a": arr}), True),
        (pa.table({"a": arr.tolist()}), True),
    ],
)
def test_wrap_array(native: IntoArray, is_wrapped: bool) -> None:  # noqa: FBT001
    """Tests that `wrap_array` wraps what narwhals supports and passes everything else through."""
    result = wrap_array(native)

    assert isinstance(result, (nw.DataFrame, nw.Series)) is is_wrapped

    if not is_wrapped:
        assert result is native


@pytest.mark.parametrize(
    ("native", "is_wrapped"),
    [
        (arr, False),  # numpy is passed through untouched
        (pd.Series(data=arr), True),
        (pl.Series(values=arr), True),
        (pa.chunked_array([arr.tolist()]), True),
    ],
)
def test_wrap_time_series(native: IntoTimeSeries, is_wrapped: bool) -> None:  # noqa: FBT001
    """Tests that `wrap_time_series` wraps what narwhals supports and passes everything else through."""
    result: object = wrap_time_series(native)

    assert isinstance(result, nw.Series) is is_wrapped

    if not is_wrapped:
        assert result is native


def test_backends_satisfy_the_protocols() -> None:
    """The wrappers check their result with `isinstance`, which only looks at member names.

    These annotations check the signatures too, so a narwhals or numpy change that breaks one fails type checking.

    `dask.array.Array` is absent as it does not conform statically: its `shape` is `tuple[int | float, ...]`, with NaN
    for an unknown chunk size.
    """
    frame = nw.from_dict({"a": arr, "ts": timestamps}, backend="pandas")
    nw_frame: NarwhalsArray = frame
    nw_series: NarwhalsArray = frame["a"]
    nw_timestamps: TimeComparable = frame["ts"]

    # The passed-through arm.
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
    """Tests that `to_boundary` returns date-like values untouched."""
    assert to_boundary(value) is value


@pytest.mark.parametrize("value", [np.datetime64("NaT", "ns"), "2023-01-01", 1, None])
def test_to_boundary_rejects_non_date_like(value: object) -> None:
    """Tests that `to_boundary` rejects anything the split arithmetic cannot consume."""
    with pytest.raises(TypeError, match="Cannot infer a time boundary from a"):
        to_boundary(value)


@pytest.mark.parametrize("unit", ["D", "s", "us", "ns"])
def test_to_boundary_converts_datetime64(unit: str) -> None:
    """Tests that a `numpy.datetime64` becomes a `datetime` at any resolution."""
    assert to_boundary(np.datetime64("2023-01-01").astype(f"datetime64[{unit}]")) == datetime(2023, 1, 1)


def test_is_between_keeps_nanoseconds() -> None:
    """Tests that `pd.Timestamp` bounds are not truncated to microseconds."""
    start = pd.Timestamp("2023-01-01 00:00:00.000000001")
    values = np.array([start.value - 1, start.value, start.value + 1]).astype("datetime64[ns]")

    assert np.array_equal(np.asarray(is_between(values, start, pd.Timestamp(2023, 1, 2))), [False, True, True])


def test_is_between_rejects_timezone_aware_bounds() -> None:
    """Tests that timezone-aware bounds are not silently converted to UTC."""
    start = datetime(2023, 1, 1, tzinfo=timezone.utc)

    with pytest.raises(TypeError, match="timezone-aware"):
        is_between(timestamps, start, start + timedelta(days=1))


def test_wrappers_reject_unsupported_objects() -> None:
    """Tests that objects which cannot be split fail with a clear error."""
    with pytest.raises(TypeError, match="Cannot split an object of type `list`"):
        wrap_array([1, 2, 3])

    with pytest.raises(TypeError, match="Cannot use an object of type `list` as time series"):
        wrap_time_series([1, 2, 3])
