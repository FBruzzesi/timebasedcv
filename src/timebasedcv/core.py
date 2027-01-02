# pyright: reportInvalidTypeVarUse=false
# The rule wants an overload without `start_dt`, but the default of `DateTimeLike` includes that case.
from __future__ import annotations

from datetime import date, datetime
from itertools import chain
from typing import TYPE_CHECKING, Any, Literal, TypeVar, get_args, overload

from dateutil.relativedelta import relativedelta

from timebasedcv._typing import FrequencyUnit, ModeType, WindowType
from timebasedcv.splitstate import SplitState
from timebasedcv.utils._backends import (
    align_bounds,
    bounds_to_datetime,
    check_same_library,
    filter_array,
    load_if_dask,
    period_bounds,
    period_mask,
    to_boundary,
    to_utc,
    wrap_array,
    wrap_time_series,
)

if TYPE_CHECKING:  # pragma: no cover
    from collections.abc import Callable, Generator
    from datetime import tzinfo
    from typing import Final

    from typing_extensions import Self

    from timebasedcv._typing import DateTimeLike, IntoArray, IntoTimeSeries

_frequency_values = get_args(FrequencyUnit)
_window_values = get_args(WindowType)
_mode_values = get_args(ModeType)

_MILLISECONDS_PER_MICROSECOND = 1_000

_DELTA_FACTORIES: Final[dict[FrequencyUnit, Callable[[int], relativedelta]]] = {
    "days": lambda value: relativedelta(days=value),
    "seconds": lambda value: relativedelta(seconds=value),
    "microseconds": lambda value: relativedelta(microseconds=value),
    # `relativedelta` has no `milliseconds` parameter, so convert the value to microseconds.
    "milliseconds": lambda value: relativedelta(microseconds=value * _MILLISECONDS_PER_MICROSECOND),
    "minutes": lambda value: relativedelta(minutes=value),
    "hours": lambda value: relativedelta(hours=value),
    "weeks": lambda value: relativedelta(weeks=value),
    "months": lambda value: relativedelta(months=value),
    "years": lambda value: relativedelta(years=value),
}
"""The function that makes the `relativedelta` of each `FrequencyUnit`.

Type checkers cannot verify `relativedelta(**{frequency: value})`, so this dictionary contains each function.
"""

_SUB_DAILY_FREQUENCIES: Final[frozenset[FrequencyUnit]] = frozenset(
    {"hours", "minutes", "seconds", "milliseconds", "microseconds"}
)

# One TypeVar for each array, to keep the type of each array.
_ArrayT1 = TypeVar("_ArrayT1", bound="IntoArray")
_ArrayT2 = TypeVar("_ArrayT2", bound="IntoArray")
_ArrayT3 = TypeVar("_ArrayT3", bound="IntoArray")


def _to_time_zone(value: DateTimeLike, time_zone: tzinfo | None) -> DateTimeLike:
    """Convert a `datetime` to `time_zone`. Return `value` unchanged if `time_zone` is `None`."""
    if isinstance(value, datetime) and time_zone is not None:
        return value.astimezone(time_zone)
    return value


def _to_exclusive_end(inclusive_end: DateTimeLike) -> DateTimeLike:
    """Return the next day for a plain `date`, or the next microsecond for a `datetime`."""
    if isinstance(inclusive_end, datetime):
        one_microsecond = relativedelta(microseconds=1)
        next_instant = to_utc(inclusive_end) + one_microsecond
        # Keep the local time if it is the same instant. In spring, 02:00 would become 03:00 on all the earlier days.
        local_end = inclusive_end + one_microsecond
        return local_end if to_utc(local_end) == next_instant else _to_time_zone(next_instant, inclusive_end.tzinfo)
    return inclusive_end + relativedelta(days=1)


class _CoreTimeBasedSplit:
    """Base class for time-based splits. Do not use this class directly.

    This class keeps the parameters and validates them. Its `_splits_from_period` method makes the splits between the
    start and the end of a period.

    Arguments:
        frequency: The time unit. Must be one of "days", "seconds", "microseconds", "milliseconds", "minutes", "hours",
            "weeks", "months" or "years".
        train_size: The minimum number of time units in the train set.
        forecast_horizon: The number of time units in the forecast set.
        gap: The number of time units between the end of the train set and the start of the forecast set.
        stride: The number of time units between two splits. `None` and 0 use the value of `forecast_horizon`.
        window: The type of window, "rolling" or "expanding".
        mode: The direction of the splits, "forward" (start to end) or "backward" (end to start).

    Raises:
        ValueError:
            - If `frequency`, `window` or `mode` is not one of the permitted values.
            - If `gap` or `stride` is negative.
            - If `train_size` or `forecast_horizon` is not 1 or more.
        TypeError: If `train_size`, `forecast_horizon`, `gap` or `stride` is not an `int`.

    You can use this class as a base for your own splitter.

    Examples:
        >>> from datetime import date
        >>> from timebasedcv.core import _CoreTimeBasedSplit
        >>> class DatesSplit(_CoreTimeBasedSplit):
        ...     def split(self, start, end):
        ...         for state in self._splits_from_period(start, end):
        ...             yield state.train_start, state.forecast_start
        >>> splitter = DatesSplit(frequency="days", train_size=10, forecast_horizon=5)
        >>> for train_start, forecast_start in splitter.split(date(2023, 1, 1), date(2023, 1, 20)):
        ...     print(f"Train from {train_start}, forecast from {forecast_start}")
        Train from 2023-01-01, forecast from 2023-01-11
        Train from 2023-01-06, forecast from 2023-01-16
    """

    # Without these declarations, pyright infers `str` for the `Literal` types.
    frequency_: FrequencyUnit
    train_size_: int
    forecast_horizon_: int
    gap_: int
    stride_: int
    window_: WindowType
    mode_: ModeType

    def __init__(  # noqa: PLR0913
        self: Self,
        *,
        frequency: FrequencyUnit,
        train_size: int,
        forecast_horizon: int,
        gap: int = 0,
        stride: int | None = None,
        window: WindowType = "rolling",
        mode: ModeType = "forward",
    ) -> None:
        self.frequency_ = frequency
        self.train_size_ = train_size
        self.forecast_horizon_ = forecast_horizon
        self.gap_ = gap
        self.stride_ = stride or forecast_horizon
        self.window_ = window
        self.mode_ = mode

        self._validate_arguments()

    def _validate_arguments(self: Self) -> None:
        """Validate the parameters of the splitter."""
        # Validate frequency
        if self.frequency_ not in _frequency_values:
            msg = f"`frequency` must be one of {_frequency_values}. Found {self.frequency_}"
            raise ValueError(msg)

        # Validate window
        if self.window_ not in _window_values:
            msg = f"`window` must be one of {_window_values}. Found {self.window_}"
            raise ValueError(msg)

        # Validate mode
        if self.mode_ not in _mode_values:
            msg = f"`mode` must be one of {_mode_values}. Found {self.mode_}"
            raise ValueError(msg)

        # Validate positive integer arguments
        # Keep in the same order as `_slot_names`. Not read with `getattr`, which returns `Any`.
        _slot_names = ("train_size_", "forecast_horizon_", "gap_", "stride_")
        _values = (self.train_size_, self.forecast_horizon_, self.gap_, self.stride_)
        _lower_bounds = (1, 1, 0, 1)

        _types = tuple(type(v) for v in _values)

        if not all(t is int for t in _types):
            msg = (
                f"(`{'`, `'.join(_slot_names)}`) arguments must be of type `int`. "
                f"Found (`{'`, `'.join(str(t) for t in _types)}`)"
            )
            raise TypeError(msg)

        if not all(v >= lb for v, lb in zip(_values, _lower_bounds, strict=True)):
            msg = (
                f"(`{'`, `'.join(_slot_names)}`) must be greater or equal than "
                f"({', '.join(map(str, _lower_bounds))}).\n"
                f"Found ({', '.join(str(v) for v in _values)})"
            )
            raise ValueError(msg)

    @property
    def name_(self: Self) -> str:
        return self.__class__.__name__

    def __repr__(self: Self) -> str:
        """Show the class name and one parameter on each line."""
        setting_names = (
            "frequency_",
            "train_size_",
            "forecast_horizon_",
            "gap_",
            "stride_",
            "window_",
            "mode_",
        )
        settings = "".join(f"\n    {name} = {getattr(self, name)}" for name in setting_names)
        return f"{self.name_}({settings}\n)"

    @property
    def train_delta(self: Self) -> relativedelta:
        """Return the `relativedelta` of `train_size`."""
        return _DELTA_FACTORIES[self.frequency_](self.train_size_)

    @property
    def forecast_delta(self: Self) -> relativedelta:
        """Return the `relativedelta` of `forecast_horizon`."""
        return _DELTA_FACTORIES[self.frequency_](self.forecast_horizon_)

    @property
    def gap_delta(self: Self) -> relativedelta:
        """Return the `relativedelta` of `gap`."""
        return _DELTA_FACTORIES[self.frequency_](self.gap_)

    @property
    def stride_delta(self: Self) -> relativedelta:
        """Return the `relativedelta` of `stride`."""
        return _DELTA_FACTORIES[self.frequency_](self.stride_)

    def _splits_from_period(
        self: Self,
        time_start: date,
        time_end: date,
    ) -> Generator[SplitState[date], None, None]:
        """Make the splits between `time_start` and `time_end`.

        The `split` and `n_splits_of` methods use this method.

        Arguments:
            time_start: The start of the period (included).
            time_end: The end of the period (included).

        Returns:
            A generator of `SplitState` objects.
        """
        if to_utc(time_start) >= to_utc(time_end):
            msg = "`time_start` must be before `time_end`."
            raise ValueError(msg)

        time_zone: tzinfo | None = None
        # A `date` plus some hours is a `datetime`, and a split cannot contain the two types.
        if self.frequency_ in _SUB_DAILY_FREQUENCIES:
            time_start, time_end = bounds_to_datetime(time_start, time_end)
            # Python adds time by local clock, and a clock change then makes the splits overlap. UTC has no such change.
            time_zone = time_start.tzinfo if isinstance(time_start, datetime) else None
            time_start, time_end = to_utc(time_start), to_utc(time_end)

        is_rolling_window = self.window_ == "rolling"

        if self.mode_ == "forward":
            train_delta = self.train_delta
            forecast_delta = self.forecast_delta
            gap_delta = self.gap_delta
            stride_delta = self.stride_delta

            train_start = time_start
            train_end = time_start + train_delta
            forecast_start = train_end + gap_delta
            forecast_end = forecast_start + forecast_delta

        else:
            train_delta = -self.train_delta
            forecast_delta = -self.forecast_delta
            gap_delta = -self.gap_delta
            stride_delta = -self.stride_delta

            forecast_end = _to_exclusive_end(time_end)
            forecast_start = forecast_end + forecast_delta
            train_end = forecast_start + gap_delta
            train_start = train_end + train_delta if is_rolling_window else time_start

        # Do not check the size of a rolling window, because it is constant. Short months can make the train period some
        # days shorter than `train_delta`, and a check would then stop the loop too early.
        while (
            (to_utc(forecast_start) <= to_utc(time_end))
            and (to_utc(train_start) >= to_utc(time_start))
            and (is_rolling_window or to_utc(train_start) <= to_utc(train_end + train_delta))
        ):
            # Polars rejects a bound in a time zone that is different from the time zone of the series.
            yield SplitState(
                _to_time_zone(train_start, time_zone),
                _to_time_zone(train_end, time_zone),
                _to_time_zone(forecast_start, time_zone),
                _to_time_zone(forecast_end, time_zone),
            )

            # Move to the next split
            train_start = train_start + stride_delta if is_rolling_window else train_start
            train_end = train_end + stride_delta
            forecast_start = forecast_start + stride_delta
            forecast_end = forecast_end + stride_delta

    def n_splits_of(
        self: Self,
        *,
        time_series: IntoTimeSeries | None = None,
        start_dt: DateTimeLike | None = None,
        end_dt: DateTimeLike | None = None,
    ) -> int:
        """Return the number of splits in a period.

        Give `time_series`, or the two bounds, or all of them.

        Arguments:
            time_series: The dates or datetimes of the samples. The type can be a series that narwhals supports, or a
                `numpy` or `dask` array.
            start_dt: The start of the period (included). The default is `time_series.min()`.
            end_dt: The end of the period (included). The default is `time_series.max()`.

        Returns:
            The number of splits.

        Raises:
            ValueError:
                - If `start_dt` is not earlier than `end_dt`.
                - If `time_series` is missing and one of the two bounds is also missing.
        """
        time_start: date
        time_end: date

        has_both_bounds = (start_dt is not None) and (end_dt is not None)
        if time_series is not None:
            wrapped_time_series = wrap_time_series(time_series)
            time_start, time_end = period_bounds(
                wrapped_time_series if has_both_bounds else load_if_dask(wrapped_time_series), start_dt, end_dt
            )
        elif (start_dt is not None) and (end_dt is not None):
            time_start, time_end = align_bounds(to_boundary(start_dt), to_boundary(end_dt))
        else:
            msg = "Either `time_series` or (`start_dt`, `end_dt`) pair must be provided."
            raise ValueError(msg)

        if has_both_bounds and to_utc(time_start) >= to_utc(time_end):
            msg = "`start_dt` must be before `end_dt`."
            raise ValueError(msg)

        return len(tuple(self._splits_from_period(time_start, time_end)))


class TimeBasedSplit(_CoreTimeBasedSplit):
    """Split data by time period. The number of samples has no effect on the dates of the splits.

    !!! warning "Do not use this class with scikit-learn"

        `TimeBasedSplit.split` returns the data and not the indices, and it needs the time series as input. For
        scikit-learn, use [`TimeBasedCVSplitter`][timebasedcv.sklearn.TimeBasedCVSplitter].

    These examples show the effect of the parameters. The symbols are:

    - `=` : one unit of the train set
    - `*` : one unit of the forecast set
    - `/` : one unit of the gap
    - `>` : one unit of the stride. An expanding train set includes these units.

    If you do not set `stride`, it is equal to `forecast_horizon`:
    ```text
    train_size, forecast_horizon, gap, stride, window = (4, 3, 0, None, "rolling")
    | ======= *****               |
    | >>>>> ======= *****         |
    |       >>>>> ======= *****   |
    |             >>>>> ======= * |

    train_size, forecast_horizon, gap, stride, window = (4, 3, 2, 2, "rolling")
    | ======= /// *****           |
    | >>> ======= /// *****       |
    |     >>> ======= /// *****   |
    |         >>> ======= /// *** |

    train_size, forecast_horizon, gap, stride, window = (4, 3, 2, 2, "expanding")
    | ======= /// *****           |
    | =========== /// *****       |
    | =============== /// *****   |
    | =================== /// *** |
    ```

    Arguments:
        frequency: The time unit. Must be one of "days", "seconds", "microseconds", "milliseconds", "minutes", "hours",
            "weeks", "months" or "years".
        train_size: The minimum number of time units in the train set.
        forecast_horizon: The number of time units in the forecast set.
        gap: The number of time units between the end of the train set and the start of the forecast set.
        stride: The number of time units between two splits. `None` and 0 use the value of `forecast_horizon`.
        window: The type of window, "rolling" or "expanding".
        mode: The direction of the splits, "forward" (start to end) or "backward" (end to start).

    Raises:
        ValueError:
            - If `frequency`, `window` or `mode` is not one of the permitted values.
            - If `gap` or `stride` is negative.
            - If `train_size` or `forecast_horizon` is not 1 or more.
        TypeError: If `train_size`, `forecast_horizon`, `gap` or `stride` is not an `int`.

    Examples:
        >>> import numpy as np
        >>> import pandas as pd
        >>> import polars as pl
        >>> import pyarrow as pa
        >>> from timebasedcv import TimeBasedSplit
        >>> time = np.arange("2023-01-01", "2023-01-23", dtype="datetime64[D]").astype("datetime64[us]")
        >>> data = {"time": time, "a": np.arange(len(time))}
        >>> splitter = TimeBasedSplit(frequency="days", train_size=10, forecast_horizon=5, gap=1)
        >>> for df in (pd.DataFrame(data), pl.DataFrame(data), pa.table(data)):
        ...     for train, forecast in splitter.split(df, time_series=df["time"]):
        ...         print(f"{type(df).__module__.split('.')[0]}: train {train.shape}, forecast {forecast.shape}")
        pandas: train (10, 2), forecast (5, 2)
        pandas: train (10, 2), forecast (5, 2)
        pandas: train (10, 2), forecast (1, 2)
        polars: train (10, 2), forecast (5, 2)
        polars: train (10, 2), forecast (5, 2)
        polars: train (10, 2), forecast (1, 2)
        pyarrow: train (10, 2), forecast (5, 2)
        pyarrow: train (10, 2), forecast (5, 2)
        pyarrow: train (10, 2), forecast (1, 2)
    """

    # These overloads keep the types of a maximum of 3 arrays. A signature with `*arrays` cannot keep more.
    @overload
    def split(
        self: Self,
        array: _ArrayT1,
        /,
        *,
        time_series: IntoTimeSeries,
        start_dt: DateTimeLike | None = ...,
        end_dt: DateTimeLike | None = ...,
        return_splitstate: Literal[False] = ...,
    ) -> Generator[tuple[_ArrayT1, _ArrayT1], None, None]: ...  # pragma: no cover

    @overload
    def split(
        self: Self,
        array: _ArrayT1,
        /,
        *,
        time_series: IntoTimeSeries,
        start_dt: DateTimeLike | None = ...,
        end_dt: DateTimeLike | None = ...,
        return_splitstate: Literal[True],
    ) -> Generator[tuple[tuple[_ArrayT1, _ArrayT1], SplitState[DateTimeLike]], None, None]: ...  # pragma: no cover

    @overload
    def split(
        self: Self,
        array: _ArrayT1,
        array2: _ArrayT2,
        /,
        *,
        time_series: IntoTimeSeries,
        start_dt: DateTimeLike | None = ...,
        end_dt: DateTimeLike | None = ...,
        return_splitstate: Literal[False] = ...,
    ) -> Generator[tuple[_ArrayT1, _ArrayT1, _ArrayT2, _ArrayT2], None, None]: ...  # pragma: no cover

    @overload
    def split(
        self: Self,
        array: _ArrayT1,
        array2: _ArrayT2,
        /,
        *,
        time_series: IntoTimeSeries,
        start_dt: DateTimeLike | None = ...,
        end_dt: DateTimeLike | None = ...,
        return_splitstate: Literal[True],
    ) -> Generator[
        tuple[tuple[_ArrayT1, _ArrayT1, _ArrayT2, _ArrayT2], SplitState[DateTimeLike]], None, None
    ]: ...  # pragma: no cover

    @overload
    def split(
        self: Self,
        array: _ArrayT1,
        array2: _ArrayT2,
        array3: _ArrayT3,
        /,
        *,
        time_series: IntoTimeSeries,
        start_dt: DateTimeLike | None = ...,
        end_dt: DateTimeLike | None = ...,
        return_splitstate: Literal[False] = ...,
    ) -> Generator[
        tuple[_ArrayT1, _ArrayT1, _ArrayT2, _ArrayT2, _ArrayT3, _ArrayT3], None, None
    ]: ...  # pragma: no cover

    @overload
    def split(
        self: Self,
        array: _ArrayT1,
        array2: _ArrayT2,
        array3: _ArrayT3,
        /,
        *,
        time_series: IntoTimeSeries,
        start_dt: DateTimeLike | None = ...,
        end_dt: DateTimeLike | None = ...,
        return_splitstate: Literal[True],
    ) -> Generator[
        tuple[tuple[_ArrayT1, _ArrayT1, _ArrayT2, _ArrayT2, _ArrayT3, _ArrayT3], SplitState[DateTimeLike]], None, None
    ]: ...  # pragma: no cover

    @overload
    def split(
        self: Self,
        *arrays: IntoArray,
        time_series: IntoTimeSeries,
        start_dt: DateTimeLike | None = ...,
        end_dt: DateTimeLike | None = ...,
        return_splitstate: Literal[False] = ...,
    ) -> Generator[tuple[Any, ...], None, None]: ...  # pragma: no cover

    @overload
    def split(
        self: Self,
        *arrays: IntoArray,
        time_series: IntoTimeSeries,
        start_dt: DateTimeLike | None = ...,
        end_dt: DateTimeLike | None = ...,
        return_splitstate: Literal[True],
    ) -> Generator[tuple[tuple[Any, ...], SplitState[DateTimeLike]], None, None]: ...  # pragma: no cover

    @overload
    def split(
        self: Self,
        *arrays: IntoArray,
        time_series: IntoTimeSeries,
        start_dt: DateTimeLike | None = ...,
        end_dt: DateTimeLike | None = ...,
        return_splitstate: bool,
    ) -> Generator[
        tuple[Any, ...] | tuple[tuple[Any, ...], SplitState[DateTimeLike]],
        None,
        None,
    ]: ...  # pragma: no cover

    def split(
        self: Self,
        *arrays: IntoArray,
        time_series: IntoTimeSeries,
        start_dt: date | None = None,
        end_dt: date | None = None,
        return_splitstate: bool = False,
    ) -> Generator[tuple[IntoArray, ...] | tuple[tuple[IntoArray, ...], SplitState[Any]], None, None]:
        """Split the arrays into train and forecast sets.

        For each split, the train set contains the samples from `train_start` (included) to `train_end` (not included).
        The forecast set contains the samples from `forecast_start` (included) to `forecast_end` (not included).

        Use `start_dt` and `end_dt` if the period is different from the period of the data. This method never selects a
        sample that is later than `end_dt`, also when `forecast_end` is later.

        Arguments:
            *arrays: The data to split. Each input must have the same length as `time_series`. All the dataframes and
                series, with `time_series`, must come from one library. All the arrays must also come from one library.
                For example, you can use `numpy` with `pandas`, but not with `dask`.
            time_series: The date or datetime of each sample, in one dimension. It is not necessary to sort it. The type
                can be a `pandas`, `polars` or `pyarrow` series, or a `numpy` or `dask` array. Other types must have
                `.min()`, `.max()` and `.shape`. They must also support comparison with a date, and `&` between the
                masks.
            start_dt: The start of the period (included). The default is `time_series.min()`.
            end_dt: The end of the period (included). The default is `time_series.max()`.
            return_splitstate: If True, also return the `SplitState` of each split. Use it when your code needs the
                dates of the split, for example to train a model only one time each week.

        Returns:
            A generator with one tuple for each split. The tuple contains the train part and the forecast part of each
                input. If `return_splitstate` is True, the generator returns `(tuple, split_state)`.

        Raises:
            ValueError:
                - If there are no arrays.
                - If the arrays and the time series do not have the same length.
                - If the time series does not have one dimension.
            TypeError: If the dataframes and series, or the arrays, come from different libraries.
        """
        n_arrays = len(arrays)
        if n_arrays == 0:
            msg = "At least one array required as input"
            raise ValueError(msg)

        wrapped_arrays = tuple(wrap_array(array) for array in arrays)
        wrapped_time_series = wrap_time_series(time_series)
        check_same_library(*wrapped_arrays, wrapped_time_series)

        ts_shape = wrapped_time_series.shape
        if len(ts_shape) != 1:
            msg = f"Time series must be 1-dimensional. Got {len(ts_shape)} dimensions."
            raise ValueError(msg)

        n_rows = wrapped_arrays[0].shape[0]

        if not all(array.shape[0] == n_rows for array in wrapped_arrays):
            msg = f"All arrays must have the same length. Got {[array.shape[0] for array in wrapped_arrays]}"
            raise ValueError(msg)

        if n_rows != ts_shape[0]:
            msg = f"Time series and arrays must have the same length. Got {n_rows} and {ts_shape[0]}"
            raise ValueError(msg)

        loaded_time_series = load_if_dask(wrapped_time_series)
        time_start, time_end = period_bounds(loaded_time_series, start_dt, end_dt)
        if self.frequency_ in _SUB_DAILY_FREQUENCIES:  # `min` below needs the type of the splits.
            time_start, time_end = bounds_to_datetime(time_start, time_end)
        exclusive_end = _to_exclusive_end(time_end)

        for split_state in self._splits_from_period(time_start, time_end):
            train_mask = period_mask(loaded_time_series, split_state.train_start, split_state.train_end)
            forecast_mask = period_mask(
                loaded_time_series, split_state.forecast_start, min(split_state.forecast_end, exclusive_end, key=to_utc)
            )

            train_forecast_arrays = tuple(
                chain.from_iterable(
                    (filter_array(array, train_mask), filter_array(array, forecast_mask)) for array in wrapped_arrays
                ),
            )

            if return_splitstate:
                yield train_forecast_arrays, split_state
            else:
                yield train_forecast_arrays


class ExpandingTimeSplit(TimeBasedSplit):
    """`TimeBasedSplit` with `window="expanding"`."""

    def __init__(
        self: Self,
        *,
        frequency: FrequencyUnit,
        train_size: int,
        forecast_horizon: int,
        gap: int = 0,
        stride: int | None = None,
        mode: ModeType = "forward",
    ) -> None:
        super().__init__(
            frequency=frequency,
            train_size=train_size,
            forecast_horizon=forecast_horizon,
            gap=gap,
            stride=stride,
            window="expanding",
            mode=mode,
        )


class RollingTimeSplit(TimeBasedSplit):
    """`TimeBasedSplit` with `window="rolling"`."""

    def __init__(
        self: Self,
        *,
        frequency: FrequencyUnit,
        train_size: int,
        forecast_horizon: int,
        gap: int = 0,
        stride: int | None = None,
        mode: ModeType = "forward",
    ) -> None:
        super().__init__(
            frequency=frequency,
            train_size=train_size,
            forecast_horizon=forecast_horizon,
            gap=gap,
            stride=stride,
            window="rolling",
            mode=mode,
        )
