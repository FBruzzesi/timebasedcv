# pyright: reportInvalidTypeVarUse=false
# The rule asks for an overload without `start_dt`, but the default of `DateTimeLike` already covers that case.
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
    wrap_array,
    wrap_time_series,
)

if TYPE_CHECKING:  # pragma: no cover
    from collections.abc import Callable, Generator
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
    # `relativedelta` has no `milliseconds` parameter, so it has to be expressed in microseconds.
    "milliseconds": lambda value: relativedelta(microseconds=value * _MILLISECONDS_PER_MICROSECOND),
    "minutes": lambda value: relativedelta(minutes=value),
    "hours": lambda value: relativedelta(hours=value),
    "weeks": lambda value: relativedelta(weeks=value),
    "months": lambda value: relativedelta(months=value),
    "years": lambda value: relativedelta(years=value),
}
"""Maps each `FrequencyUnit` to a factory building the corresponding `relativedelta`.

Written out as type checkers cannot verify `relativedelta(**{frequency: value})`.
"""

_SUB_DAILY_FREQUENCIES: Final[frozenset[FrequencyUnit]] = frozenset(
    {"hours", "minutes", "seconds", "milliseconds", "microseconds"}
)

# One TypeVar per array, so that the type of each one is preserved.
_ArrayT1 = TypeVar("_ArrayT1", bound="IntoArray")
_ArrayT2 = TypeVar("_ArrayT2", bound="IntoArray")
_ArrayT3 = TypeVar("_ArrayT3", bound="IntoArray")

_DateT = TypeVar("_DateT", bound=date)


def _to_exclusive_end(inclusive_end: _DateT) -> _DateT:
    """Return the next day for a plain `date`, else the next microsecond."""
    if isinstance(inclusive_end, datetime):
        # Addition resets `fold`, which marks the second pass of a repeated hour.
        return (inclusive_end + relativedelta(microseconds=1)).replace(fold=inclusive_end.fold)
    return inclusive_end + relativedelta(days=1)


class _CoreTimeBasedSplit:
    """Base class for time based splits. This class is not meant to be used directly.

    `_CoreTimeBasedSplit` implements all the logics to set up a time based splits class.

    In particular it implements `_splits_from_period` which is used to generate splits from a given time period (from
    start to end dates) from the given arguments of the class (frequency, train_size, forecast_horizon, gap, stride and
    window type).

    Arguments:
        frequency: The frequency (or time unit) of the time series. Must be one of "days", "seconds", "microseconds",
            "milliseconds", "minutes", "hours", "weeks", "months" or "years". Each maps to an offset built with
            `relativedelta` from the python `dateutil` library. Note that `relativedelta` has no `milliseconds`
            argument, so that unit is expressed as the equivalent number of microseconds.
        train_size: Defines the minimum number of time units required to be in the train set.
        forecast_horizon: Specifies the number of time units to forecast.
        gap: Sets the number of time units to skip between the end of the train set and the start of the forecast set.
        stride: How many time unit to move forward after each split. If `None` (or set to 0), the stride is equal to the
            `forecast_horizon` quantity.
        window: The type of window to use, either "rolling" or "expanding".
        mode: Determines in which orders the splits are generated, either "forward" (start to end) or "backward"
            (end to start).

    Raises:
        ValueError:
            * If `frequency` is not one of "days", "seconds", "microseconds", "milliseconds", "minutes", "hours",
            "weeks", "months" or "years".
            * If `window` is not one of "rolling" or "expanding".
            * If `mode` is not one of "forward" or "backward"
            * If `train_size`, `forecast_horizon`, `gap` or `stride` are not strictly positive.

        TypeError: If `train_size`, `forecast_horizon`, `gap` or `stride` are not of type `int`.

    Although `_CoreTimeBasedSplit` is not meant to be used directly, it can be used as a template to create new time
    based splits classes.

    Examples:
        ```python
        from timebasedcv.core import _CoreTimeBasedSplit


        class MyTimeBasedSplit(_CoreTimeBasedSplit):
            ...

            def split(self, X, timeseries):
                # Implement the split method to return a generator

                for split in self._splits_from_period(timeseries.min(), timeseries.max()):
                    # Do something with the split to compute the train and forecast sets
                    ...
                    yield X_train, y_test
        ```
    """

    # Declared as pyright would otherwise infer `str` for the `Literal` unions.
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
        """Post init used to validate the TimeSpacedSplit attributes."""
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
        """Custom repr method."""
        _attrs = (
            "frequency_",
            "train_size_",
            "forecast_horizon_",
            "gap_",
            "stride_",
            "window_",
        )
        _values = tuple(getattr(self, _attr) for _attr in _attrs)
        _new_line_tab = "\n    "

        return f"{self.name_}(\n    {_new_line_tab.join(f'{s} = {v}' for s, v in zip(_attrs, _values, strict=True))}\n)"

    @property
    def train_delta(self: Self) -> relativedelta:
        """Returns the `relativedelta` object corresponding to the `train_size`."""
        return _DELTA_FACTORIES[self.frequency_](self.train_size_)

    @property
    def forecast_delta(self: Self) -> relativedelta:
        """Returns the `relativedelta` object corresponding to the `forecast_horizon`."""
        return _DELTA_FACTORIES[self.frequency_](self.forecast_horizon_)

    @property
    def gap_delta(self: Self) -> relativedelta:
        """Returns the `relativedelta` object corresponding to the `gap` and `frequency`."""
        return _DELTA_FACTORIES[self.frequency_](self.gap_)

    @property
    def stride_delta(self: Self) -> relativedelta:
        """Returns the `relativedelta` object corresponding to `stride`."""
        return _DELTA_FACTORIES[self.frequency_](self.stride_)

    def _splits_from_period(
        self: Self,
        time_start: date,
        time_end: date,
    ) -> Generator[SplitState[date], None, None]:
        """Generate splits from `time_start` to `time_end` based on the parameters passed to the class instance.

        This is the core iteration that generates splits. It is used by the `split` method to generate splits from the
        time series.

        Arguments:
            time_start: The start of the time period (included).
            time_end: The end of the time period (included).

        Returns:
            A generator of `SplitState` instances.
        """
        if time_start >= time_end:
            msg = "`time_start` must be before `time_end`."
            raise ValueError(msg)

        # Adding hours to a `date` returns a `datetime`, and a split cannot mix the two.
        if self.frequency_ in _SUB_DAILY_FREQUENCIES:
            time_start, time_end = bounds_to_datetime(time_start, time_end)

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

        # A rolling window keeps its size by construction. Checking it would stop too early when months are clipped to
        # their last day, as that makes the train period a few days shorter than `train_delta`.
        while (
            (forecast_start <= time_end)
            and (train_start >= time_start)
            and (is_rolling_window or train_start <= train_end + train_delta)
        ):
            yield SplitState(train_start, train_end, forecast_start, forecast_end)

            # Update state values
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
        """Returns the number of splits that can be generated from `time_series`.

        Arguments:
            time_series: The series to infer the period from. Any eager series narwhals supports, or a `numpy`/`dask`
                array of datetimes.
            start_dt: The start date and time of the time series (included). If not provided, it will be inferred from
                `time_series`.
            end_dt: The end date and time of the time series (included). If not provided, it will be inferred from
                `time_series`.

        Returns:
            The number of splits that can be generated from the given time series.

        Raises:
            ValueError:
                - If both `start_dt` and `end_dt` are provided and `start_dt` is greater than or equal to `end_dt`.
                - If neither `time_series` nor (`start_dt`, `end_dt`) pair is provided.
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

        if has_both_bounds and time_start >= time_end:
            msg = "`start_dt` must be before `end_dt`."
            raise ValueError(msg)

        return len(tuple(self._splits_from_period(time_start, time_end)))


class TimeBasedSplit(_CoreTimeBasedSplit):
    """`TimeBasedSplit` generates splits based on time periods, independently from the number of samples in each split.

    It inherits from [`_CoreTimeBasedSplit`][timebasedcv.core._CoreTimeBasedSplit] and it only implements the `.split()`
    method and logic.

    !!! warning "Differences with scikit-learn"

        `TimeBasedSplit` is **not** compatible with
        [scikit-learn CV Splitters](https://scikit-learn.org/stable/common_pitfalls.html#id3){:target="_blank"}.

        In fact, we have made the (opinioned) choice to:

        * Return the sliced arrays from `.split(...)`, while scikit-learn CV Splitters return train and test indices of
            the split.
        * Require to pass the time series as input to `.split(...)` method, while scikit-learn CV Splitters require to
            provide only `X, y, groups` to `.split(...)`.
        * Such time series is used to generate the boolean masks with which we slice the original arrays into train and
            test for each split.

        If you are looking for a class compatible with scikit-learn, check out our
        [`TimeBasedCVSplitter`][timebasedcv.sklearn.TimeBasedCVSplitter] in the `timebasedcv.sklearn` module.

    A few examples on how splits are generated given the parameters. Let:

    - `=` : train period unit
    - `*` : forecast period unit
    - `/` : gap period unit
    - `>` : stride period unit (absorbed in `=` if `window="expanding"`)

    Recall also that if `stride` is not provided, it is set to `forecast_horizon`:
    ```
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
        frequency: The frequency (or time unit) of the time series. Must be one of "days", "seconds", "microseconds",
            "milliseconds", "minutes", "hours", "weeks", "months" or "years". Each maps to an offset built with
            `relativedelta` from the python `dateutil` library. Note that `relativedelta` has no `milliseconds`
            argument, so that unit is expressed as the equivalent number of microseconds.
        train_size: Defines the minimum number of time units required to be in the train set.
        forecast_horizon: Specifies the number of time units to forecast.
        gap: Sets the number of time units to skip between the end of the train set and the start of the forecast set.
        stride: How many time unit to move forward after each split. If `None` (or set to 0), the stride is equal to the
            `forecast_horizon` quantity.
        window: The type of window to use, either "rolling" or "expanding".
        mode: Determines in which orders the splits are generated, either "forward" (start to end) or "backward"
            (end to start).

    Raises:
        ValueError:
            * If `frequency` is not one of "days", "seconds", "microseconds", "milliseconds", "minutes", "hours",
            "weeks", "months" or "years".
            * If `window` is not one of "rolling" or "expanding".
            * If `mode` is not one of "forward" or "backward"
            * If `train_size`, `forecast_horizon`, `gap` or `stride` are not strictly positive.

        TypeError: If `train_size`, `forecast_horizon`, `gap` or `stride` are not of type `int`.


    Examples:
        ```python
        # Let's first generate some data
        import pandas as pd
        import numpy as np

        RNG = np.random.default_rng(seed=42)

        dates = pd.Series(pd.date_range("2023-01-01", "2023-01-31", freq="D"))
        size = len(dates)

        df = (
            pd.concat(
                [
                    pd.DataFrame(
                        {
                            "time": pd.date_range(start, end, periods=_size, inclusive="left"),
                            "a": RNG.normal(size=_size - 1),
                            "b": RNG.normal(size=_size - 1),
                        }
                    )
                    for start, end, _size in zip(
                        dates[:-1],
                        dates[1:],
                        RNG.integers(2, 24, size - 1),
                    )
                ]
            )
            .reset_index(drop=True)
            .assign(y=lambda t: t[["a", "b"]].sum(axis=1) + RNG.normal(size=t.shape[0]) / 25)
        )

        df.set_index("time").resample("D").agg(count=("y", np.size)).head(5)
        ```

        ```terminal
                    count
        time
        2023-01-01      2
        2023-01-02     18
        2023-01-03     15
        2023-01-04     10
        2023-01-05     10
        ```

        Now let's run split the data with the provided `TimeBasedSplit` instance:

        ```py
        from timebasedcv import TimeBasedSplit


        tbs = TimeBasedSplit(
            frequency="days", train_size=10, forecast_horizon=5, gap=1, stride=3
        )
        X, y, time_series = df.loc[:, ["a", "b"]], df["y"], df["time"]

        for X_train, X_forecast, y_train, y_forecast in tbs.split(
            X, y, time_series=time_series
        ):
            print(f"Train: {X_train.shape}, Forecast: {X_forecast.shape}")
        ```

        ```terminal
        Train: (100, 2), Forecast: (51, 2)
        Train: (114, 2), Forecast: (50, 2)
        ...
        Train: (124, 2), Forecast: (40, 2)
        Train: (137, 2), Forecast: (22, 2)
        ```
    """

    # The types of up to 3 arrays are preserved. A variadic signature cannot express more.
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
        """Returns a generator of split arrays based on the `time_series`.

        The `time_series` argument is split on split state values to create boolean masks for training - from train_
        start (included) to train_end (excluded) - and forecast - from forecast_start (included) to forecast_end
        (excluded). These masks are then used to index the arrays passed as arguments.

        The `start_dt` and `end_dt` arguments can be used to specify the start and end of the time period. If provided,
        they are used in place of the `time_series.min()` and `time_series.max()` respectively. Both ends are included.
        Samples after `end_dt` are never selected, even if `forecast_end` of the split state is later.

        This is useful because the series does not necessarily starts from the first date and/or terminates in the last
        date of the time period of interest.

        The `return_splitstate` argument can be used to return the `SplitState` instance for each split. This can be
        useful if a particular logic has to be applied only on specific cases (e.g. if first day of the week, then
        retrain a model).

        By returning the split state, the user has the freedom and flexibility to apply any logic.

        Arguments:
            *arrays: The arrays to split. Must have the same length as `time_series`. Dataframes and series, including
                `time_series`, must all come from the same library, and so must arrays. For example, `numpy` arrays can
                be combined with `pandas` dataframes, but not with `dask` arrays.
            time_series: The 1-dimensional series of date-like values used to build the boolean masks. It is not
                required to be sorted. Any eager series narwhals supports (`pandas`, `polars`, `pyarrow`) is accepted,
                as is a `numpy` or `dask` array of datetimes. Anything else must support `.min()`, `.max()`, `.shape`,
                elementwise comparison against a date-like scalar, and `&` between the resulting masks.
            start_dt: The start of the time period (included). If provided, it is used in place of `time_series.min()`.
            end_dt: The end of the time period (included). If provided, it is used in place of `time_series.max()`.
            return_splitstate: Whether to return the `SplitState` instance for each split.

                - If True, the generator yields tuples of the form `(train_forecast_arrays, split_state)`, where
                `train_forecast_arrays` is a tuple of arrays containing the training and forecast data, and
                `split_state` is a `SplitState` instance representing the current split.
                - If False, the generator yields tuples of the form `train_forecast_arrays`.

        Returns:
            A generator of tuples of arrays containing the training and forecast data.
                Each tuple corresponds to a split generated by the `TimeBasedSplit` instance. If `return_splitstate` is
                True, each tuple is of the form `(train_forecast_arrays, split_state)`, othersiwe it is of the form
                `train_forecast_arrays`.

        Raises:
            ValueError:
                - If no arrays are provided as input.
                - If the arrays provided have different lengths.
                - If the length of the time series does not match the length of the arrays.
            TypeError: If dataframes and series, or arrays, come from different libraries.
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
        if self.frequency_ in _SUB_DAILY_FREQUENCIES:  # `min` below needs the type the splits have.
            time_start, time_end = bounds_to_datetime(time_start, time_end)
        exclusive_end = _to_exclusive_end(time_end)

        for split in self._splits_from_period(time_start, time_end):
            train_mask = period_mask(loaded_time_series, split.train_start, split.train_end)
            forecast_mask = period_mask(
                loaded_time_series, split.forecast_start, min(split.forecast_end, exclusive_end)
            )

            train_forecast_arrays = tuple(
                chain.from_iterable(
                    (filter_array(array, train_mask), filter_array(array, forecast_mask)) for array in wrapped_arrays
                ),
            )

            if return_splitstate:
                yield train_forecast_arrays, split
            else:
                yield train_forecast_arrays


class ExpandingTimeSplit(TimeBasedSplit):  # pragma: no cover
    """Alias for `TimeBasedSplit(..., window="expanding")`."""

    def __init__(
        self: Self,
        *,
        frequency: FrequencyUnit,
        train_size: int,
        forecast_horizon: int,
        gap: int = 0,
        stride: int | None = None,
        mode: ModeType,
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


class RollingTimeSplit(TimeBasedSplit):  # pragma: no cover
    """Alias for `TimeBasedSplit(..., window="rolling")`."""

    def __init__(
        self: Self,
        *,
        frequency: FrequencyUnit,
        train_size: int,
        forecast_horizon: int,
        gap: int = 0,
        stride: int | None = None,
        mode: ModeType,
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
