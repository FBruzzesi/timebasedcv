from __future__ import annotations

from datetime import date, datetime
from typing import TYPE_CHECKING, TypeVar

import narwhals.stable.v1 as nw
import numpy as np
from narwhals.dependencies import is_pandas_index

from timebasedcv._typing import MaskIndexable, NarwhalsArray, NarwhalsMask, TimeComparable

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from timebasedcv._typing import BoolMask, IntoArray, IntoTimeSeries

__all__ = (
    "check_same_library",
    "default_indexing_method",
    "index_array",
    "is_between",
    "to_boundary",
    "wrap_array",
    "wrap_time_series",
)

ArrayT = TypeVar("ArrayT", bound="MaskIndexable")


def wrap_array(array: IntoArray) -> MaskIndexable:
    """Wrap `array` in narwhals if it is a supported native frame or series, otherwise pass it through.

    Arguments:
        array: The array-like to wrap.

    Returns:
        A narwhals `DataFrame`/`Series`, or `array` unchanged.

    Raises:
        TypeError: If `array` is neither supported by narwhals nor indexable by a boolean mask.
    """
    wrapped = nw.from_native(array, eager_only=True, allow_series=True, strict=False)
    # pyright picks an overload that ignores the pass-through case, hence the suppression.
    if not isinstance(wrapped, MaskIndexable):  # pyright: ignore[reportUnnecessaryIsInstance]
        msg = f"Cannot split an object of type `{type(array).__name__}`: it must have a `shape` and support indexing."
        raise TypeError(msg)
    return wrapped


def wrap_time_series(time_series: IntoTimeSeries) -> TimeComparable:
    """Wrap `time_series` in narwhals if it is a supported native series, otherwise pass it through.

    Arguments:
        time_series: The series-like to wrap.

    Returns:
        A narwhals `Series`, or `time_series` unchanged.

    Raises:
        TypeError: If `time_series` is neither supported by narwhals nor comparable elementwise.
    """
    wrapped = nw.from_native(time_series, series_only=True, strict=False)
    if not isinstance(wrapped, TimeComparable):
        msg = (
            f"Cannot use an object of type `{type(time_series).__name__}` as time series: it must have a `shape` and "
            "support `min`, `max` and comparisons."
        )
        raise TypeError(msg)
    return wrapped


def to_boundary(value: object) -> date:
    """Convert a scalar taken from a time series to a date usable as a split boundary.

    [`TimeComparable`][timebasedcv._typing.TimeComparable] reports `min`/`max` as `object`, as what a backend yields
    depends on the backend: pandas returns a `Timestamp`, polars a `date` or `datetime`, numpy a `numpy.datetime64` and
    dask a lazy 0-dimensional array of it.

    Arguments:
        value: A scalar produced by a backend, typically from `Series.min()` or `Series.max()`.

    Returns:
        `value` unchanged if it is a `date`, `datetime` or `pandas.Timestamp`. A `numpy.datetime64` is converted to
            `datetime`, truncated to microseconds.

    Raises:
        TypeError: If `value` is not date-like, or is `NaT`.
    """
    if isinstance(value, date):
        # `datetime` and `pandas.Timestamp` are both `date` subclasses, so this covers all three accepted types.
        return value

    scalar = np.asarray(value)  # Computes `value` if it is lazy.
    if scalar.dtype.kind == "M":
        # `item` returns an `int` at nanosecond resolution, and a `date` at day resolution.
        scalar = scalar.astype("datetime64[us]")

    boundary: object = scalar.item()
    if isinstance(boundary, date):
        return boundary

    msg = (
        f"Cannot infer a time boundary from a `{type(value).__name__}` value. Expected `date`, `datetime`, "
        "`pandas.Timestamp` or `numpy.datetime64`, and not `NaT`. Pass `start_dt` and `end_dt` explicitly instead."
    )
    raise TypeError(msg)


def is_between(time_series: TimeComparable, start: date, end: date) -> BoolMask:
    """Compute the mask of the values of `time_series` in `[start, end)`.

    Arguments:
        time_series: The wrapped time series.
        start: The start of the period, included.
        end: The end of the period, excluded.

    Returns:
        The boolean mask.

    Raises:
        TypeError: If `time_series` is a `datetime64` array and `start` or `end` are timezone-aware.
    """
    # Compared by type as timezone-aware pandas dtypes also have kind "M", and they do support aware bounds.
    dtype: object = getattr(time_series, "dtype", None)
    if isinstance(dtype, np.dtype) and dtype.kind == "M":
        lower, upper = _to_datetime64(start), _to_datetime64(end)
        return (time_series >= lower) & (time_series < upper)
    return (time_series >= start) & (time_series < end)


def _to_datetime64(value: date) -> np.datetime64:
    """Convert `value` to the only scalar that `datetime64` arrays of every resolution can be compared against."""
    if isinstance(value, datetime) and value.tzinfo is not None:
        msg = "Cannot compare a `datetime64` time series, which has no timezone, with timezone-aware bounds."
        raise TypeError(msg)

    # Through a string as `np.datetime64(value)` drops the nanoseconds of a `pd.Timestamp`.
    return np.datetime64(value.isoformat())


def check_same_library(*arrays: MaskIndexable | TimeComparable) -> None:
    """Check that all dataframes and series share one library, and that all arrays share one library.

    The two groups are independent: `numpy` arrays can be combined with `pandas` dataframes, but `numpy` cannot be mixed
    with `dask`, nor `pandas` with `polars`.

    Arguments:
        *arrays: The wrapped arrays, including the time series.

    Raises:
        TypeError: If either group contains more than one library.
    """
    dataframe_libraries: set[str] = set()
    array_libraries: set[str] = set()
    for array in arrays:
        if isinstance(array, NarwhalsArray):
            dataframe_libraries.add(str(array.implementation))
        elif is_pandas_index(array):  # Valid as time series, but not wrapped by narwhals.
            dataframe_libraries.add("pandas")
        elif isinstance(array, np.ndarray):  # Subclasses can be defined in any module.
            array_libraries.add("numpy")
        else:
            array_libraries.add(type(array).__module__.split(".")[0])

    # Not left to the libraries: polars silently selects no rows given a pandas mask.
    for kind, libraries in (("dataframes and series", dataframe_libraries), ("arrays", array_libraries)):
        if len(libraries) > 1:
            msg = f"All {kind} must come from the same library. Got {', '.join(sorted(libraries))}."
            raise TypeError(msg)


def index_array(array: MaskIndexable, mask: BoolMask) -> IntoArray:
    """Slice a single wrapped array with a boolean `mask`, returning a native object.

    Arguments:
        array: The wrapped array to slice.
        mask: The boolean mask to slice by. If both come from a dataframe library, it must be the same one, see
            [`check_same_library`][timebasedcv.utils._backends.check_same_library].

    Returns:
        The selected subset, as a native (non-narwhals) object of the same type as the original input.
    """
    if isinstance(array, NarwhalsArray):
        # narwhals accepts its own series or a list as mask, not a numpy or dask array.
        return array.filter(mask if isinstance(mask, NarwhalsMask) else _to_numpy_mask(mask).tolist()).to_native()

    return default_indexing_method(array, _to_numpy_mask(mask) if isinstance(mask, NarwhalsMask) else mask)


def _to_numpy_mask(mask: BoolMask) -> NDArray[np.bool_]:
    """Convert `mask` to numpy, with nulls (from missing dates) not selected."""
    if isinstance(mask, NarwhalsMask):
        return np.asarray(mask.fill_null(value=False), dtype=np.bool_)
    return np.asarray(mask, dtype=np.bool_)


def default_indexing_method(arr: ArrayT, mask: BoolMask) -> ArrayT:
    """Index `arr` with a boolean `mask`, for array types narwhals does not consume natively.

    Applies to `numpy.ndarray`, `dask.array.Array` and anything else satisfying
    [`MaskIndexable`][timebasedcv._typing.MaskIndexable]. Narwhals-native frames and series are filtered by
    [`index_array`][timebasedcv.utils._backends.index_array] instead and never reach this function.

    Arguments:
        arr: The array-like to index.
        mask: The boolean mask to use for indexing.

    Returns:
        The subset of `arr` selected by `mask`, of the same type as `arr`.

    Raises:
        ValueError: If `arr` and `mask` have different lengths.
    """
    if len(arr) != len(mask):
        msg = "Length of arr and mask must be equal."
        raise ValueError(msg)
    # Checked, not asserted: `MaskIndexable.__getitem__` returns `Self`, so the type checkers confirm that
    # mask indexing preserves `ArrayT`.
    return arr[mask]
