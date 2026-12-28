from __future__ import annotations

from datetime import date
from typing import TYPE_CHECKING, TypeVar

import narwhals.stable.v1 as nw

from timebasedcv._typing import MaskIndexable, NarwhalsArray, TimeComparable

if TYPE_CHECKING:
    from timebasedcv._typing import BoolMask, IntoArray, IntoTimeSeries

__all__ = (
    "default_indexing_method",
    "index_array",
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
    """Narrow a scalar taken from a time series to a date usable as a split boundary.

    [`TimeComparable`][timebasedcv._typing.TimeComparable] reports `min`/`max` as `object` rather than `Any`, because
    what a backend yields for its own minimum is genuinely not knowable statically: pandas returns a `Timestamp`, numpy
    and dask return a `numpy.datetime64`. This function is the single place that turns such a value into something the
    split arithmetic can use, which is what lets the boundary be typed rather than `Any` everywhere downstream.

    Arguments:
        value: A scalar produced by a backend, typically from `Series.min()` or `Series.max()`.

    Returns:
        `value`, narrowed to `date`.

    Raises:
        TypeError: If `value` is not date-like. In particular a `numpy` or `dask` time series yields
            `numpy.datetime64`, which supports neither `relativedelta` arithmetic nor `SplitState`'s validation; pass
            `start_dt` and `end_dt` explicitly for those backends.
    """
    if isinstance(value, date):
        # `datetime` and `pandas.Timestamp` are both `date` subclasses, so this covers all three accepted types.
        return value

    msg = (
        f"Cannot infer a time boundary from a `{type(value).__name__}` value. Expected `date`, `datetime` or "
        "`pandas.Timestamp`. For a numpy or dask time series, pass `start_dt` and `end_dt` explicitly."
    )
    raise TypeError(msg)


def index_array(array: MaskIndexable, mask: BoolMask) -> IntoArray:
    """Slice a single wrapped array with a boolean `mask`, returning a native object.

    Arguments:
        array: The wrapped array to slice.
        mask: The boolean mask to slice by.

    Returns:
        The selected subset, as a native (non-narwhals) object of the same type as the original input.
    """
    if isinstance(array, NarwhalsArray):
        return array.filter(mask).to_native()
    return default_indexing_method(array, mask)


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
