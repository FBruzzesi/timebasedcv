from __future__ import annotations

from datetime import date, datetime, time, timezone
from typing import TYPE_CHECKING, TypeGuard, TypeVar

import narwhals.stable.v2 as nw
from narwhals.dependencies import get_numpy, get_pandas, is_numpy_array, is_pandas_index

from timebasedcv._typing import MaskIndexable, NarwhalsArray, PytzTimezone, TimeComparable

if TYPE_CHECKING:
    from datetime import tzinfo

    import numpy as np
    from numpy.typing import NDArray

    from timebasedcv._typing import DateTimeLike, IntoArray, IntoTimeSeries, Mask

__all__ = (
    "align_bounds",
    "bounds_to_datetime",
    "check_same_library",
    "filter_array",
    "load_if_dask",
    "period_bounds",
    "period_mask",
    "to_boundary",
    "to_time_zone",
    "to_utc",
    "wrap_array",
    "wrap_time_series",
)

SeriesT = TypeVar("SeriesT")


def wrap_array(array: IntoArray) -> MaskIndexable:
    """Convert `array` to a narwhals object if narwhals supports it. If not, return it unchanged.

    Raises:
        TypeError: If narwhals does not support `array`, and `array` does not accept a boolean mask as index.
    """
    wrapped = nw.from_native(array, eager_only=True, allow_series=True, pass_through=True)
    if not isinstance(wrapped, MaskIndexable) or not wrapped.shape:  # An array without dimensions has an empty shape.
        msg = f"Cannot split an object of type `{type(array).__name__}`: it must have a `shape` and support indexing."
        raise TypeError(msg)
    return wrapped


def wrap_time_series(time_series: IntoTimeSeries) -> TimeComparable:
    """Convert `time_series` to a narwhals series if narwhals supports it. If not, return it unchanged.

    Raises:
        TypeError: If narwhals does not support `time_series`, and `time_series` does not support comparison.
    """
    wrapped = nw.from_native(time_series, series_only=True, pass_through=True)
    if not isinstance(wrapped, TimeComparable):
        msg = (
            f"Cannot use an object of type `{type(time_series).__name__}` as time series: it must have a `shape` and "
            "support `min`, `max` and comparisons."
        )
        raise TypeError(msg)
    if isinstance(wrapped, nw.Series) and isinstance(wrapped.dtype, nw.Datetime) and wrapped.dtype.time_unit == "ms":
        # Polars converts the bound to the unit of the series. This removes the microsecond of an exclusive end.
        return wrapped.cast(nw.Datetime("us", wrapped.dtype.time_zone))
    return wrapped


def load_if_dask(time_series: SeriesT) -> SeriesT | NDArray[np.generic]:
    """Load a dask array in memory. If not, dask calculates it again for each bound and mask."""
    if hasattr(time_series, "__dask_graph__"):
        # NOTE: `dask.array` needs numpy, so numpy is always available here.
        import numpy as np  # noqa: PLC0415

        return np.asarray(time_series)
    return time_series


def _is_valid_date(value: object) -> TypeGuard[date]:
    """Return True if `value` is a `date`. `pd.NaT` is also a `date`, but it is not equal to itself."""
    return isinstance(value, date) and value == value  # noqa: PLR0124


def to_boundary(value: object) -> date:
    """Convert the minimum or the maximum of a time series to a date that can be the bound of a split.

    Returns:
        `value` unchanged if it is a `date`, `datetime` or `pandas.Timestamp`. If it is a `numpy.datetime64`, a
            `datetime` without the nanoseconds.

    Raises:
        TypeError: If `value` is not a date, or is `NaT`.
    """
    if _is_valid_date(value):
        return value

    if get_numpy() is not None:
        import numpy as np  # noqa: PLC0415

        scalar = np.asarray(value)
        if scalar.dtype.kind == "M":
            # `item` returns an `int` for nanoseconds, and a `date` for days.
            scalar = scalar.astype("datetime64[us]")

        boundary: object = scalar.item()
        if _is_valid_date(boundary):
            return boundary

    msg = (
        f"Cannot infer a time boundary from a `{type(value).__name__}` value. Expected `date`, `datetime`, "
        "`pandas.Timestamp` or `numpy.datetime64`, and not `NaT`. Pass `start_dt` and `end_dt` explicitly instead."
    )
    raise TypeError(msg)


def _to_datetime(value: date, *, timezone_of: date | None = None) -> datetime:
    """Convert a plain `date` to midnight in the time zone of `timezone_of`. Return a `datetime` unchanged."""
    if isinstance(value, datetime):
        return value

    time_zone = timezone_of.tzinfo if isinstance(timezone_of, datetime) else None
    midnight = datetime.combine(value, time.min)
    if isinstance(time_zone, PytzTimezone):
        return time_zone.localize(midnight)
    return midnight.replace(tzinfo=time_zone)


def to_utc(value: DateTimeLike) -> DateTimeLike:
    """Convert `value` to UTC. Return it unchanged if it has no time zone.

    Compare bounds in UTC: if they have the same `tzinfo`, Python ignores the offset, which is wrong in a repeated hour.
    """
    if isinstance(value, datetime) and value.tzinfo is not None:
        return value.astimezone(timezone.utc)
    return value


def to_time_zone(value: DateTimeLike, time_zone: tzinfo | None) -> DateTimeLike:
    """Convert `value` to `time_zone`. Return it unchanged if it is a plain `date` or if `time_zone` is `None`."""
    if isinstance(value, datetime) and time_zone is not None:
        return value.astimezone(time_zone)
    return value


def align_bounds(start: date, end: date) -> tuple[date, date]:
    """Convert `start` and `end` to the same type.

    A plain `date` becomes midnight in the time zone of the other bound.
    """
    if type(start) is type(end):
        return start, end

    start, end = _to_datetime(start, timezone_of=end), _to_datetime(end, timezone_of=start)
    pd = get_pandas()
    if pd is not None and (isinstance(start, pd.Timestamp) or isinstance(end, pd.Timestamp)):
        return to_boundary(pd.Timestamp(start)), to_boundary(pd.Timestamp(end))
    return start, end


def bounds_to_datetime(start: date, end: date) -> tuple[date, date]:
    """Convert plain `date` bounds to midnight. Return `datetime` bounds unchanged."""
    return _to_datetime(start), _to_datetime(end)


def period_bounds(time_series: TimeComparable, start_dt: date | None, end_dt: date | None) -> tuple[date, date]:
    """Return the bounds of the period. If a bound is missing, get it from `time_series`."""
    start, end = align_bounds(to_boundary(start_dt or time_series.min()), to_boundary(end_dt or time_series.max()))
    if isinstance(start, datetime):
        return start, end
    if isinstance(time_series, nw.Series):
        if time_series.dtype != nw.Datetime:
            return start, end
        # Two plain dates have no time zone, so get it from the series.
        earliest = to_boundary(time_series.min())
        return align_bounds(start, earliest)[0], align_bounds(end, earliest)[0]
    return bounds_to_datetime(start, end) if _has_datetime64_dtype(time_series) else (start, end)


def _has_datetime64_dtype(time_series: TimeComparable) -> bool:
    """Return True if an array or a pandas index contains datetimes without a time zone."""
    # NOTE: narwhals does not wrap arrays and pandas indices. The two types need numpy, so numpy is available here.
    import numpy as np  # noqa: PLC0415

    # Check the type also. pandas dtypes with a time zone have kind "M" too, but they support bounds with a time zone.
    dtype: object = getattr(time_series, "dtype", None)
    return isinstance(dtype, np.dtype) and dtype.kind == "M"


def period_mask(time_series: TimeComparable, start: date, end: date) -> Mask:
    """Return the mask of the values of `time_series` from `start` (included) to `end` (not included).

    The mask does not select missing dates.

    Raises:
        TypeError: If `time_series` is a `datetime64` array, and `start` or `end` has a time zone.
    """
    if isinstance(time_series, nw.Series):
        return ((time_series >= start) & (time_series < end)).fill_null(value=False)  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]

    import numpy as np  # noqa: PLC0415

    lower, upper = (_to_datetime64(start), _to_datetime64(end)) if _has_datetime64_dtype(time_series) else (start, end)
    return np.asarray((time_series >= lower) & (time_series < upper), dtype=np.bool_)


def _to_datetime64(value: date) -> np.datetime64:
    """Convert `value` to `numpy.datetime64`. All `datetime64` arrays support comparison with this type."""
    if isinstance(value, datetime) and value.tzinfo is not None:
        msg = "Cannot compare a `datetime64` time series, which has no timezone, with timezone-aware bounds."
        raise TypeError(msg)

    # Use a string, because `np.datetime64(value)` removes the nanoseconds of a `pd.Timestamp`.
    import numpy as np  # noqa: PLC0415

    return np.datetime64(value.isoformat())


def check_same_library(*arrays: MaskIndexable | TimeComparable) -> None:
    """Check that all the dataframes and series come from one library, and all the arrays come from one library.

    The two groups are independent. You can use `numpy` with `pandas`, but not with `dask`.

    Arguments:
        *arrays: The arrays after `wrap_array` and `wrap_time_series`. Include the time series.

    Raises:
        TypeError: If one of the groups contains more than one library.
    """
    dataframe_libraries: set[str] = set()
    array_libraries: set[str] = set()
    for array in arrays:
        if isinstance(array, NarwhalsArray):
            dataframe_libraries.add(array.implementation.name.lower())  # Its `str` changes with the narwhals version.
        elif is_pandas_index(array):  # It can be a time series, but narwhals does not wrap it.
            dataframe_libraries.add("pandas")
        elif is_numpy_array(array):  # A subclass can come from any module.
            array_libraries.add("numpy")
        else:
            array_libraries.add(type(array).__module__.split(".")[0])

    for kind, libraries in (("dataframes and series", dataframe_libraries), ("arrays", array_libraries)):
        if len(libraries) > 1:
            msg = f"All {kind} must come from the same library. Got {', '.join(sorted(libraries))}."
            raise TypeError(msg)


def filter_array(array: MaskIndexable, mask: Mask) -> IntoArray:
    """Select the rows where `mask` is true. Return an object of the original type."""
    if isinstance(array, NarwhalsArray):
        if isinstance(mask, nw.Series):
            return array.filter(mask).to_native()
        # Use a series, because a list can be 40 times slower.
        return array.filter(nw.new_series("mask", mask, nw.Boolean(), backend=array.implementation)).to_native()
    # Use `astype`, because pandas 1.x returns an object array for nullable booleans.
    return array[mask.to_numpy().astype(bool) if isinstance(mask, nw.Series) else mask]
