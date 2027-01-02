from __future__ import annotations

from contextlib import nullcontext as does_not_raise
from datetime import date, datetime, timezone
from typing import TYPE_CHECKING, Any, TypeAlias, TypedDict, get_args
from unittest.mock import patch
from zoneinfo import ZoneInfo

import dask.array as da
import narwhals.stable.v2 as nw
import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pytest
from dateutil.relativedelta import relativedelta

from tests.conftest import _ARRAY_CONSTRUCTORS
from timebasedcv import ExpandingTimeSplit, RollingTimeSplit, TimeBasedSplit
from timebasedcv._typing import FrequencyUnit, IntoArray
from timebasedcv.core import _DELTA_FACTORIES, _CoreTimeBasedSplit
from timebasedcv.sklearn import TimeBasedCVSplitter

if TYPE_CHECKING:
    from collections.abc import Iterable
    from contextlib import AbstractContextManager

    from numpy.typing import NDArray
    from typing_extensions import assert_type

    from tests.conftest import ArrayConstructor, Backend, CvKwargs, GeneratedTestData
    from timebasedcv import SplitState
    from timebasedcv._typing import IntoTimeSeries, ModeType, WindowType

    def check_public_types(cv: TimeBasedSplit, frame: pl.DataFrame, series: pl.Series, ts: pd.Timestamp) -> None:
        """Check the types that users get. Only type checkers use this function, and the tests do not call it."""
        for split in cv.split(frame, series, time_series=series):
            assert_type(split, tuple[pl.DataFrame, pl.DataFrame, pl.Series, pl.Series])
        for arrays, state in cv.split(frame, time_series=series, return_splitstate=True):
            assert_type(arrays, tuple[pl.DataFrame, pl.DataFrame])
            assert_type(state, SplitState[date])
        for _, state_ts in cv.split(frame, time_series=series, start_dt=ts, return_splitstate=True):
            assert_type(state_ts, SplitState[pd.Timestamp])
        assert_type(SplitState(ts, ts, ts, ts), SplitState[pd.Timestamp])


DateTimeValue: TypeAlias = date
"""A concrete date-like split boundary.

Spelled as `date` rather than `datetime | date | pd.Timestamp`: `pd.Timestamp` is a subclass of `datetime`, which is a
subclass of `date`, so `date` already describes all three.
"""

RNG = np.random.default_rng(seed=42)

# A set of valid arguments
start_dt = pd.Timestamp(2023, 1, 1)
end_dt = pd.Timestamp(2023, 1, 31)

time_series = pd.Series(pd.date_range(start_dt, end_dt, freq="D"))
size = len(time_series)


features = RNG.normal(size=(size, 2))
df = pd.DataFrame(data=features, columns=["a", "b"]).assign(date=time_series, y=features.sum(axis=1))

X, y = df[["a", "b"]], df["y"]

err_msg_freq = (
    "`frequency` must be one of "
    r"\('days', 'seconds', 'microseconds', 'milliseconds', 'minutes', 'hours', 'weeks', 'months', 'years'\)"
)
err_msg_int = r"\(`train_size_`, `forecast_horizon_`, `gap_`, `stride_`\) arguments must be of type `int`."
err_msg_lower_bound = r"must be greater or equal than \(1, 1, 0, 1\)"
err_msg_window = r"`window` must be one of \('rolling', 'expanding'\)"
err_msg_mode = r"`mode` must be one of \('forward', 'backward'\)"
err_msg_time_order = r"(`time_start` must be before `time_end`)|(`start_dt` must be before `end_dt`)."
err_msg_no_time = r"Either `time_series` or \(`start_dt`, `end_dt`\) pair must be provided."
err_msg_shape = "Invalid shape: "


# Tests for _CoreTimeBasedSplit


@pytest.mark.parametrize(
    ("arg_name", "arg_value", "context"),
    [
        ("frequency", "days", does_not_raise()),
        ("frequency", "hours", does_not_raise()),
        ("frequency", "test", pytest.raises(ValueError, match=err_msg_freq)),
        ("frequency", 123, pytest.raises(ValueError, match=err_msg_freq)),
        ("train_size", 7, does_not_raise()),
        ("train_size", 1.0, pytest.raises(TypeError, match=err_msg_int)),
        ("train_size", "test", pytest.raises(TypeError, match=err_msg_int)),
        ("train_size", -123, pytest.raises(ValueError, match=err_msg_lower_bound)),
        ("forecast_horizon", 7, does_not_raise()),
        ("forecast_horizon", 1.0, pytest.raises(TypeError, match=err_msg_int)),
        ("forecast_horizon", "test", pytest.raises(TypeError, match=err_msg_int)),
        ("forecast_horizon", -123, pytest.raises(ValueError, match=err_msg_lower_bound)),
        ("gap", 0, does_not_raise()),
        ("gap", 7, does_not_raise()),
        ("gap", 1.0, pytest.raises(TypeError, match=err_msg_int)),
        ("gap", "test", pytest.raises(TypeError, match=err_msg_int)),
        ("gap", -123, pytest.raises(ValueError, match=err_msg_lower_bound)),
        ("stride", None, does_not_raise()),
        ("stride", 7, does_not_raise()),
        ("stride", 1.0, pytest.raises(TypeError, match=err_msg_int)),
        ("stride", "test", pytest.raises(TypeError, match=err_msg_int)),
        ("stride", -1, pytest.raises(ValueError, match=err_msg_lower_bound)),
        ("window", "rolling", does_not_raise()),
        ("window", "expanding", does_not_raise()),
        ("window", "test", pytest.raises(ValueError, match=err_msg_window)),
        ("window", 123, pytest.raises(ValueError, match=err_msg_window)),
        ("mode", "forward", does_not_raise()),
        ("mode", "backward", does_not_raise()),
        ("mode", "test", pytest.raises(ValueError, match=err_msg_mode)),
        ("mode", 123, pytest.raises(ValueError, match=err_msg_mode)),
    ],
)
def test_core_init(
    base_kwargs: CvKwargs,
    arg_name: str,
    arg_value: str | float | None,
    context: AbstractContextManager[object],
) -> None:
    """Tests the constructor of _CoreTimeBasedSplit with different values."""
    with context:
        # Use `dict[str, Any]`, because many values in the table have an incorrect type, and this test checks the
        # runtime validation. With `CvKwargs`, the type checkers reject these values.
        kwargs: dict[str, Any] = {**base_kwargs, arg_name: arg_value}
        obj = _CoreTimeBasedSplit(**kwargs)

        assert repr(obj) == (
            "_CoreTimeBasedSplit("
            f"\n    frequency_ = {kwargs['frequency']}"
            f"\n    train_size_ = {kwargs['train_size']}"
            f"\n    forecast_horizon_ = {kwargs['forecast_horizon']}"
            f"\n    gap_ = {kwargs['gap']}"
            f"\n    stride_ = {kwargs['stride'] or kwargs['forecast_horizon']}"
            f"\n    window_ = {kwargs['window']}"
            f"\n    mode_ = {kwargs['mode']}"
            "\n)"
        )


@pytest.mark.parametrize(
    ("frequency", "train_size", "forecast_horizon", "gap", "stride", "expected_deltas"),
    [
        (
            "days",
            7,
            7,
            1,
            None,
            (relativedelta(days=7), relativedelta(days=7), relativedelta(days=1), relativedelta(days=7)),
        ),
        (
            "hours",
            48,
            24,
            0,
            2,
            (relativedelta(hours=48), relativedelta(hours=24), relativedelta(hours=0), relativedelta(hours=2)),
        ),
        (
            "weeks",
            4,
            1,
            1,
            1,
            (relativedelta(weeks=4), relativedelta(weeks=1), relativedelta(weeks=1), relativedelta(weeks=1)),
        ),
        (
            # `relativedelta` has no `milliseconds` keyword, so the code converts the value to microseconds. Before
            # this conversion, each `*_delta` property raised `TypeError` for this frequency.
            "milliseconds",
            250,
            500,
            10,
            100,
            (
                relativedelta(microseconds=250_000),
                relativedelta(microseconds=500_000),
                relativedelta(microseconds=10_000),
                relativedelta(microseconds=100_000),
            ),
        ),
    ],
)
def test_core_properties(
    frequency: FrequencyUnit,
    train_size: int,
    forecast_horizon: int,
    gap: int,
    stride: int | None,
    expected_deltas: tuple[relativedelta, relativedelta, relativedelta, relativedelta],
) -> None:
    """Tests that the properties of _CoreTimeBasedSplit return the correct deltas."""
    cv = _CoreTimeBasedSplit(
        frequency=frequency,
        train_size=train_size,
        forecast_horizon=forecast_horizon,
        gap=gap,
        stride=stride,
    )
    expected_train, expected_forecast, expected_gap, expected_stride = expected_deltas

    assert cv.train_delta == expected_train
    assert cv.forecast_delta == expected_forecast
    assert cv.gap_delta == expected_gap
    assert cv.stride_delta == expected_stride


def test_core_properties_every_frequency_is_usable() -> None:
    """Each `FrequencyUnit` gives a `relativedelta`, and no error.

    This is a regression test. `relativedelta` has no `milliseconds` keyword, so `frequency="milliseconds"` raised
    `TypeError` in each `*_delta` property. The test uses `get_args`, and thus includes new units automatically.
    """
    assert set(_DELTA_FACTORIES) == set(get_args(FrequencyUnit))

    for frequency in _DELTA_FACTORIES:
        cv = _CoreTimeBasedSplit(frequency=frequency, train_size=2, forecast_horizon=1, gap=1, stride=1)

        assert isinstance(cv.train_delta, relativedelta), f"train_delta failed for {frequency}"
        assert isinstance(cv.forecast_delta, relativedelta), f"forecast_delta failed for {frequency}"
        assert isinstance(cv.gap_delta, relativedelta), f"gap_delta failed for {frequency}"
        assert isinstance(cv.stride_delta, relativedelta), f"stride_delta failed for {frequency}"


@pytest.mark.parametrize(
    ("time_start", "time_end", "context"),
    [
        (datetime(2023, 1, 1), datetime(2023, 1, 31), does_not_raise()),
        (datetime(2023, 1, 1), datetime(2022, 1, 1), pytest.raises(ValueError, match=err_msg_time_order)),
        (date(2023, 1, 1), date(2023, 1, 31), does_not_raise()),
        (date(2023, 1, 1), date(2022, 1, 1), pytest.raises(ValueError, match=err_msg_time_order)),
        (pd.Timestamp(2023, 1, 1), pd.Timestamp(2023, 1, 31), does_not_raise()),
        (pd.Timestamp(2023, 1, 1), pd.Timestamp(2022, 1, 1), pytest.raises(ValueError, match=err_msg_time_order)),
    ],
)
def test_core_splits_from_period(
    valid_kwargs: CvKwargs,
    time_start: DateTimeValue,
    time_end: DateTimeValue,
    context: AbstractContextManager[object],
) -> None:
    """Tests the _CoreTimeBasedSplit._splits_from_period method."""
    cv = _CoreTimeBasedSplit(**valid_kwargs)

    with context:
        n_splits = sum(1 for _ in cv._splits_from_period(time_start, time_end))
        assert n_splits == cv.n_splits_of(start_dt=time_start, end_dt=time_end)

        # An end of type `date` includes all of the day. An end of type `datetime` includes only that moment.
        ts = pd.Series(pd.date_range(time_start, time_end, freq="D"))
        assert n_splits == cv.n_splits_of(time_series=ts if isinstance(time_start, datetime) else ts.dt.date)


def test_core_splits_from_period_invalid(base_kwargs: CvKwargs) -> None:
    """Tests the _CoreTimeBasedSplit._splits_from_period method with invalid arguments."""
    with pytest.raises(ValueError, match=err_msg_no_time):  # noqa: PT012
        cv = _CoreTimeBasedSplit(**base_kwargs)
        cv.n_splits_of(start_dt=start_dt)


def test_n_splits_of_single_bound(base_kwargs: CvKwargs) -> None:
    """`n_splits_of` agrees with `split` if you give only one bound."""
    cv = TimeBasedSplit(**base_kwargs)
    start, end = pd.Timestamp(2023, 1, 5), pd.Timestamp(2023, 1, 25)

    n_splits = cv.n_splits_of(time_series=time_series, start_dt=start)
    assert n_splits == len(list(cv.split(X, time_series=time_series, start_dt=start))) > 0
    assert n_splits < cv.n_splits_of(time_series=time_series)

    n_splits = cv.n_splits_of(time_series=time_series, end_dt=end)
    assert n_splits == len(list(cv.split(X, time_series=time_series, end_dt=end))) > 0
    assert n_splits < cv.n_splits_of(time_series=time_series)


def test_core_n_splits_of_unordered_bounds(base_kwargs: CvKwargs) -> None:
    """`n_splits_of` rejects a `start_dt` that is not earlier than `end_dt`, and makes no splits."""
    cv = _CoreTimeBasedSplit(**base_kwargs)

    with pytest.raises(ValueError, match=r"`start_dt` must be before `end_dt`."):
        cv.n_splits_of(start_dt=end_dt, end_dt=start_dt)


# Tests for TimeBasedSplit


class _InvalidSplitKwargs(TypedDict, total=False):
    """The arguments that make a valid `split` call invalid."""

    arrays: tuple[IntoArray, ...]
    time_series: IntoTimeSeries
    start_dt: pd.Timestamp
    end_dt: pd.Timestamp


@pytest.mark.parametrize(
    "kwargs",
    [
        {"arrays": ()},  # No arrays
        {"arrays": (X, y[:-1])},  # Arrays with different lengths
        {"time_series": time_series[:-1]},
        # Arrays and time series with different lengths
        {"start_dt": pd.Timestamp(2023, 1, 1), "end_dt": pd.Timestamp(2023, 1, 1)},
    ],
)
def test_timebasedcv_split_invalid(valid_kwargs: CvKwargs, kwargs: _InvalidSplitKwargs) -> None:
    """Test the TimeBasedSplit.split method with invalid arguments."""
    cv = TimeBasedSplit(**valid_kwargs)
    arrays_ = kwargs.get("arrays", (X, y))
    time_series_ = kwargs.get("time_series", time_series)
    start_dt_ = kwargs.get("start_dt")
    end_dt_ = kwargs.get("end_dt")

    with pytest.raises(ValueError):  # noqa: PT011
        next(cv.split(*arrays_, time_series=time_series_, start_dt=start_dt_, end_dt=end_dt_))


def test_timebasedcv_split_rejects_multidimensional_time_series(valid_kwargs: CvKwargs) -> None:
    """`split` rejects a `time_series` that has more than one dimension."""
    cv = TimeBasedSplit(**valid_kwargs)
    ts_2d = np.arange(size * 2).reshape(size, 2)

    with pytest.raises(ValueError, match=r"Time series must be 1-dimensional. Got 2 dimensions."):
        next(cv.split(X, time_series=ts_2d))


@pytest.mark.parametrize("return_splitstate", [True, False])
def test_timebasedcv_split_dataframes(
    valid_kwargs: CvKwargs,
    backend: Backend,
    generate_test_data: GeneratedTestData,
    return_splitstate: bool,  # noqa: FBT001
) -> None:
    """Tests the TimeBasedSplit.split method with different dataframe libraries."""
    cv = TimeBasedSplit(**valid_kwargs)

    start_dt_, end_dt_, time_series_, X_, y_ = generate_test_data

    data = {
        "x0": X_[:, 0],
        "x1": X_[:, 1],
        "y": y_,
        "ts": time_series_,
    }

    frame = nw.from_dict(data, backend=backend)

    features = frame.select("x0", "x1").to_native()
    target = frame["y"].to_native()
    timestamps = frame["ts"].to_native()

    expected_len = 4  # Two arrays, and each one has a train part and a forecast part

    # Use a branch for each literal, and not the `bool` parameter. The type checkers then select the correct
    # `return_splitstate` overload, and can check the code below.
    if return_splitstate:
        train_forecast, _ = next(
            cv.split(
                features, target, time_series=timestamps, start_dt=start_dt_, end_dt=end_dt_, return_splitstate=True
            ),
        )
    else:
        train_forecast = next(
            cv.split(
                features,
                target,
                time_series=timestamps,
                start_dt=start_dt_,
                end_dt=end_dt_,
                return_splitstate=False,
            ),
        )

    assert len(train_forecast) == expected_len


# Tests of the exact dates


def test_split_boundaries_forward_rolling() -> None:
    """Tests the exact dates of forward rolling splits."""
    expected_splits = 6
    cv = TimeBasedSplit(
        frequency="days", train_size=3, forecast_horizon=2, gap=1, stride=2, window="rolling", mode="forward"
    )
    splits = list(cv._splits_from_period(date(2023, 1, 1), date(2023, 1, 15)))

    assert len(splits) == expected_splits

    expected = [
        (date(2023, 1, 1), date(2023, 1, 4), date(2023, 1, 5), date(2023, 1, 7)),
        (date(2023, 1, 3), date(2023, 1, 6), date(2023, 1, 7), date(2023, 1, 9)),
        (date(2023, 1, 5), date(2023, 1, 8), date(2023, 1, 9), date(2023, 1, 11)),
        (date(2023, 1, 7), date(2023, 1, 10), date(2023, 1, 11), date(2023, 1, 13)),
        (date(2023, 1, 9), date(2023, 1, 12), date(2023, 1, 13), date(2023, 1, 15)),
        (date(2023, 1, 11), date(2023, 1, 14), date(2023, 1, 15), date(2023, 1, 17)),
    ]

    it = zip(splits, expected, strict=True)
    for split, (train_start, train_end, forecast_start, forecast_end) in it:
        assert split.train_start == train_start
        assert split.train_end == train_end
        assert split.forecast_start == forecast_start
        assert split.forecast_end == forecast_end


def test_split_boundaries_backward_rolling() -> None:
    """Tests the exact dates of backward rolling splits."""
    expected_splits = 5
    cv = TimeBasedSplit(
        frequency="days", train_size=3, forecast_horizon=2, gap=1, stride=2, window="rolling", mode="backward"
    )
    splits = list(cv._splits_from_period(date(2023, 1, 1), date(2023, 1, 15)))

    assert len(splits) == expected_splits

    expected = [
        (date(2023, 1, 10), date(2023, 1, 13), date(2023, 1, 14), date(2023, 1, 16)),
        (date(2023, 1, 8), date(2023, 1, 11), date(2023, 1, 12), date(2023, 1, 14)),
        (date(2023, 1, 6), date(2023, 1, 9), date(2023, 1, 10), date(2023, 1, 12)),
        (date(2023, 1, 4), date(2023, 1, 7), date(2023, 1, 8), date(2023, 1, 10)),
        (date(2023, 1, 2), date(2023, 1, 5), date(2023, 1, 6), date(2023, 1, 8)),
    ]
    it = zip(splits, expected, strict=True)
    for split, (train_start, train_end, forecast_start, forecast_end) in it:
        assert split.train_start == train_start
        assert split.train_end == train_end
        assert split.forecast_start == forecast_start
        assert split.forecast_end == forecast_end


def test_backward_rolling_months_from_month_end() -> None:
    """Months of different lengths do not stop the backward rolling splits too early."""
    expected_splits = 36
    cv = TimeBasedSplit(frequency="months", train_size=3, forecast_horizon=1, window="rolling", mode="backward")
    # The first forecast ends on April 30th, the day after the end of the period.
    splits = list(cv._splits_from_period(date(2020, 1, 1), date(2023, 4, 29)))

    assert len(splits) == expected_splits
    assert splits[-1].train_start == date(2020, 1, 28)


def test_split_boundaries_forward_expanding() -> None:
    """Tests the exact dates of forward expanding splits."""
    expected_splits = 6
    cv = TimeBasedSplit(
        frequency="days", train_size=3, forecast_horizon=2, gap=1, stride=2, window="expanding", mode="forward"
    )
    splits = list(cv._splits_from_period(date(2023, 1, 1), date(2023, 1, 15)))

    assert len(splits) == expected_splits

    for split in splits:
        assert split.train_start == date(2023, 1, 1), "Expanding window always starts from the beginning"

    expected_train_ends = [
        date(2023, 1, 4),
        date(2023, 1, 6),
        date(2023, 1, 8),
        date(2023, 1, 10),
        date(2023, 1, 12),
        date(2023, 1, 14),
    ]
    for split, expected_te in zip(splits, expected_train_ends, strict=True):
        assert split.train_end == expected_te


def test_split_content_shapes_and_ordering() -> None:
    """Tests that the arrays have the correct shape, and that train is earlier than forecast."""
    cv = TimeBasedSplit(
        frequency="days", train_size=5, forecast_horizon=3, gap=0, stride=3, window="rolling", mode="forward"
    )

    ts = pd.Series(pd.date_range("2023-01-01", "2023-01-20", freq="D"))
    rng = np.random.default_rng(seed=123)
    _y = pd.Series(rng.normal(size=len(ts)))

    all_splits = list(cv.split(_y, time_series=ts, return_splitstate=True))
    assert len(all_splits) > 0

    for (train, forecast), split_state in all_splits:
        assert len(train) > 0, "Train set must be non-empty"
        assert len(forecast) > 0 or split_state.forecast_end > ts.max(), "Forecast should be non-empty within range"

        assert split_state.train_start <= split_state.train_end
        assert split_state.train_end <= split_state.forecast_start
        assert split_state.forecast_start <= split_state.forecast_end


def test_split_rolling_constant_train_size() -> None:
    """Tests that the train period of a rolling window has a constant length."""
    cv = TimeBasedSplit(
        frequency="days", train_size=5, forecast_horizon=3, gap=0, stride=3, window="rolling", mode="forward"
    )

    ts = pd.Series(pd.date_range("2023-01-01", "2023-01-20", freq="D"))
    rng = np.random.default_rng(seed=123)
    _y = pd.Series(rng.normal(size=len(ts)))

    train_periods = [
        split_state.train_end - split_state.train_start
        for _, split_state in cv.split(_y, time_series=ts, return_splitstate=True)
    ]

    assert len(set(train_periods)) == 1, "Rolling window should have constant train period length"


def test_split_expanding_nondecreasing_train_size() -> None:
    """Tests that the train period of an expanding window never becomes shorter."""
    cv = TimeBasedSplit(
        frequency="days", train_size=5, forecast_horizon=3, gap=0, stride=3, window="expanding", mode="forward"
    )

    ts = pd.Series(pd.date_range("2023-01-01", "2023-01-20", freq="D"))
    rng = np.random.default_rng(seed=123)
    _y = pd.Series(rng.normal(size=len(ts)))

    prev_length = None
    for _, split_state in cv.split(_y, time_series=ts, return_splitstate=True):
        current_length = split_state.train_end - split_state.train_start
        if prev_length is not None:
            assert current_length >= prev_length, "Expanding window train period should be non-decreasing"
        prev_length = current_length


# Smoke tests for alias classes


def test_expanding_time_split_smoke() -> None:
    """Smoke test for ExpandingTimeSplit."""
    cv = ExpandingTimeSplit(frequency="days", train_size=5, forecast_horizon=3, gap=0)
    assert cv.window_ == "expanding"
    assert cv.mode_ == "forward"

    splits = list(cv._splits_from_period(date(2023, 1, 1), date(2023, 1, 15)))
    assert len(splits) > 0

    for split in splits:
        assert split.train_start == date(2023, 1, 1)


def test_rolling_time_split_smoke() -> None:
    """Smoke test for RollingTimeSplit."""
    cv = RollingTimeSplit(frequency="days", train_size=5, forecast_horizon=3, gap=0)
    assert cv.window_ == "rolling"
    assert cv.mode_ == "forward"

    splits = list(cv._splits_from_period(date(2023, 1, 1), date(2023, 1, 15)))
    assert len(splits) > 0

    train_deltas = {split.train_end - split.train_start for split in splits}
    assert len(train_deltas) == 1


@pytest.mark.parametrize("return_splitstate", [True, False])
def test_timebasedcv_split_arrays(
    valid_kwargs: CvKwargs,
    array_constructor: ArrayConstructor,
    generate_test_data: GeneratedTestData,
    return_splitstate: bool,  # noqa: FBT001
) -> None:
    """Tests the TimeBasedSplit.split method with different array libraries."""
    cv = TimeBasedSplit(**valid_kwargs)

    start_dt_, end_dt_, time_series_, X_, y_ = generate_test_data

    features = array_constructor(X_)
    target = array_constructor(y_)
    timestamps = array_constructor(time_series_)

    expected_len = 4  # Two arrays, and each one has a train part and a forecast part

    if return_splitstate:
        train_forecast, _ = next(
            cv.split(
                features, target, time_series=timestamps, start_dt=start_dt_, end_dt=end_dt_, return_splitstate=True
            ),
        )
    else:
        train_forecast = next(
            cv.split(
                features,
                target,
                time_series=timestamps,
                start_dt=start_dt_,
                end_dt=end_dt_,
                return_splitstate=False,
            ),
        )

    assert len(train_forecast) == expected_len


@pytest.mark.parametrize("unit", ["D", "s", "us", "ns"])
@pytest.mark.parametrize("bounds_type", [None, date, datetime, pd.Timestamp])
def test_split_datetime64_arrays_match_pandas(
    base_kwargs: CvKwargs,
    array_constructor: ArrayConstructor,
    unit: str,
    bounds_type: type[date] | None,
) -> None:
    """Numpy, dask and pandas give the same splits, for each time unit, with bounds and without bounds."""
    cv = TimeBasedSplit(**base_kwargs)
    index = np.arange(size)
    dates = time_series.to_numpy().astype(f"datetime64[{unit}]")

    start, end = (None, None) if bounds_type is None else (bounds_type(2023, 1, 1), bounds_type(2023, 1, 31))
    result = list(
        cv.split(array_constructor(index), time_series=array_constructor(dates), start_dt=start, end_dt=end),
    )
    expected = list(cv.split(index, time_series=time_series))

    assert len(result) == len(expected) > 0
    for result_arrays, expected_arrays in zip(result, expected, strict=True):
        for result_array, expected_array in zip(result_arrays, expected_arrays, strict=True):
            assert np.array_equal(np.asarray(result_array), expected_array)

    assert cv.n_splits_of(time_series=array_constructor(dates)) == len(expected)


def test_split_dataframes_with_arrays(
    array_constructor: ArrayConstructor, base_kwargs: CvKwargs, backend: Backend
) -> None:
    """You can use numpy or dask with one dataframe library, also if a date is missing."""
    cv = TimeBasedSplit(**base_kwargs)
    index = np.arange(size)
    dates = time_series.to_numpy().copy()
    dates[3] = np.datetime64("NaT", "ns")
    start, end = datetime(2023, 1, 1), datetime(2023, 1, 31)

    # With `tolist`, the missing date is a null and not a `NaT` value.
    frame = nw.from_dict({"i": index, "t": dates.astype("datetime64[us]").tolist()}, backend=backend)
    arrays = [array_constructor(index), frame.select("i").to_native(), frame["i"].to_native()]
    expected = list(cv.split(index, time_series=dates, start_dt=start, end_dt=end))
    assert len(expected) > 0

    for ts in (array_constructor(dates), frame["t"].to_native()):
        for result, (train, forecast) in zip(
            cv.split(*arrays, time_series=ts, start_dt=start, end_dt=end), expected, strict=True
        ):
            for position, array in enumerate(arrays):
                result_train, result_forecast = result[2 * position : 2 * position + 2]
                assert type(result_train) is type(array)
                assert np.array_equal(np.asarray(result_train).ravel(), train)
                assert np.array_equal(np.asarray(result_forecast).ravel(), forecast)


def test_split_rejects_different_dataframe_libraries(base_kwargs: CvKwargs) -> None:
    """`split` rejects different dataframe libraries in the arrays, or in the arrays and the time series."""
    cv = TimeBasedSplit(**base_kwargs)
    frame_pl = pl.DataFrame({"a": np.arange(size)})

    with pytest.raises(TypeError, match=r"must come from the same library. Got pandas, .*polars"):
        next(cv.split(frame_pl, time_series=pd.DatetimeIndex(time_series)))

    with pytest.raises(TypeError, match=r"must come from the same library. Got .*pandas.*, .*polars"):
        next(cv.split(frame_pl, time_series=time_series))

    with pytest.raises(TypeError, match=r"must come from the same library. Got .*pandas.*, .*polars"):
        next(cv.split(X, frame_pl, time_series=time_series.to_numpy()))


def test_split_rejects_different_array_libraries(base_kwargs: CvKwargs) -> None:
    """`split` rejects different array libraries in the arrays, or in the arrays and the time series."""
    cv = TimeBasedSplit(**base_kwargs)
    array_np = np.arange(size)
    array_da = _ARRAY_CONSTRUCTORS[1](array_np)

    with pytest.raises(TypeError, match=r"All arrays must come from the same library. Got dask, numpy"):
        next(cv.split(array_da, time_series=time_series.to_numpy()))

    with pytest.raises(TypeError, match=r"All arrays must come from the same library. Got dask, numpy"):
        next(cv.split(array_np, array_da, time_series=time_series))


def test_split_loads_dask_time_series_once(base_kwargs: CvKwargs) -> None:
    """Dask calculates the time series only one time, and the arrays that `split` returns have a known length."""
    from_array = _ARRAY_CONSTRUCTORS[1]
    cv = TimeBasedSplit(**base_kwargs)

    # The annotations of `compute` in `dask` are not complete.
    with patch.object(da.Array, "compute", autospec=True, side_effect=da.Array.compute) as compute:  # pyright: ignore[reportUnknownMemberType]
        splits = list(cv.split(from_array(np.arange(size)), X, time_series=from_array(time_series.to_numpy())))

    compute.assert_called_once()
    assert [len(train) for train, *_ in splits] == [base_kwargs["train_size"]] * len(splits)


def test_split_datetime_index(base_kwargs: CvKwargs) -> None:
    """A pandas index is a valid time series for arrays and pandas dataframes, with a time zone and without one."""
    cv = TimeBasedSplit(**base_kwargs)
    index = pd.DatetimeIndex(time_series)
    expected = len(list(cv.split(X, time_series=time_series)))

    for ts in (index, index.tz_localize("Europe/Rome")):
        assert len(list(cv.split(X, y.to_numpy(), time_series=ts))) == expected > 0
        assert len(list(TimeBasedCVSplitter(time_series=ts, **base_kwargs).split(X))) == expected


def test_split_timezone_aware(base_kwargs: CvKwargs, backend: Backend) -> None:
    """A time zone does not change the splits, with bounds and without bounds."""
    cv = TimeBasedSplit(**base_kwargs)
    index = np.arange(size)
    frame = nw.from_dict({"t": time_series.to_numpy()}, backend=backend)
    aware = frame.select(nw.col("t").dt.replace_time_zone("UTC"))["t"].to_native()
    expected = list(cv.split(index, time_series=time_series))

    for start, end in (
        (None, None),
        (datetime(2023, 1, 1, tzinfo=timezone.utc), datetime(2023, 1, 31, tzinfo=timezone.utc)),
    ):
        result = list(cv.split(index, time_series=aware, start_dt=start, end_dt=end))
        assert len(result) == len(expected) > 0
        for result_arrays, expected_arrays in zip(result, expected, strict=True):
            for result_array, expected_array in zip(result_arrays, expected_arrays, strict=True):
                assert np.array_equal(result_array, expected_array)


_TIME_SERIES: dict[str, IntoTimeSeries] = {
    "numpy": time_series.to_numpy(),
    "pandas": time_series,
    "pandas-index": pd.DatetimeIndex(time_series),
    "pandas-object": pd.Series(time_series.dt.date, dtype=object),
    "polars-datetime": pl.Series(time_series.tolist()),
    "polars-datetime-ms": pl.Series(time_series.tolist(), dtype=pl.Datetime("ms")),
    "polars-date": pl.Series(time_series.dt.date.tolist()),
    "pyarrow": pa.chunked_array([time_series.tolist()]),
    "pyarrow-date": pa.chunked_array([time_series.dt.date.tolist()]),
}


@pytest.mark.parametrize("series_name", list(_TIME_SERIES))
@pytest.mark.parametrize("start_type", [None, date, datetime, pd.Timestamp])
@pytest.mark.parametrize("end_type", [None, date, datetime, pd.Timestamp])
def test_split_bounds_of_different_types(
    window: WindowType,
    mode: ModeType,
    series_name: str,
    start_type: type[date] | None,
    end_type: type[date] | None,
) -> None:
    """The type of the bounds changes the splits only if the bounds and the series are all dates."""
    if series_name == "pandas-object" and {start_type, end_type} & {datetime, pd.Timestamp}:
        pytest.skip("Python does not compare the `date` objects in the series with a `datetime`.")

    cv = TimeBasedSplit(frequency="days", train_size=10, forecast_horizon=5, stride=2, window=window, mode=mode)
    index = np.arange(size)
    ts = _TIME_SERIES[series_name]
    start = None if start_type is None else start_type(2023, 1, 3)
    end = None if end_type is None else end_type(2023, 1, 28)

    # An end of type `date` includes all of the day. An end of type `datetime` includes only that moment.
    is_date_series = series_name in {"pandas-object", "polars-date", "pyarrow-date"}
    is_date_period = is_date_series and not {start_type, end_type} & {datetime, pd.Timestamp}
    to_bound = pd.Timestamp.date if is_date_period else pd.Timestamp

    result = list(cv.split(index, time_series=ts, start_dt=start, end_dt=end))
    expected = list(
        cv.split(
            index,
            time_series=_TIME_SERIES["pandas-object"] if is_date_period else time_series,
            start_dt=to_bound(start_dt if start is None else pd.Timestamp(start)),
            end_dt=to_bound(end_dt if end is None else pd.Timestamp(end)),
        )
    )

    assert len(result) == len(expected) > 0
    for result_arrays, expected_arrays in zip(result, expected, strict=True):
        for result_array, expected_array in zip(result_arrays, expected_arrays, strict=True):
            assert np.array_equal(result_array, expected_array)

    assert cv.n_splits_of(time_series=ts, start_dt=start, end_dt=end) == len(expected)


@pytest.mark.parametrize("series_name", list(_TIME_SERIES))
def test_split_backward_includes_latest_row(window: WindowType, series_name: str) -> None:
    """The first backward forecast ends with the latest row, and has `forecast_horizon` rows."""
    cv = TimeBasedSplit(frequency="days", train_size=10, forecast_horizon=5, window=window, mode="backward")

    train, forecast = next(cv.split(np.arange(size), time_series=_TIME_SERIES[series_name]))

    assert forecast.tolist() == [26, 27, 28, 29, 30]
    assert train.tolist() == list(range(16 if window == "rolling" else 0, 26))


@pytest.mark.parametrize("series_name", list(_TIME_SERIES))
def test_split_forward_excludes_rows_after_end_dt(series_name: str) -> None:
    """The last forward forecast stops at `end_dt`, but its `SplitState` shows the full period."""
    ts, end = _TIME_SERIES[series_name], date(2023, 1, 23)
    kwargs: CvKwargs = {"frequency": "days", "train_size": 10, "forecast_horizon": 5}

    splits = list(TimeBasedSplit(**kwargs).split(np.arange(size), time_series=ts, end_dt=end, return_splitstate=True))
    forecasts = [forecast.tolist() for (_, forecast), _ in splits]

    assert forecasts == [[10, 11, 12, 13, 14], [15, 16, 17, 18, 19], [20, 21, 22]]
    assert splits[-1][1].forecast_end.day == 26  # noqa: PLR2004
    splitter = TimeBasedCVSplitter(time_series=ts, end_dt=end, **kwargs)
    assert [forecast.tolist() for _, forecast in splitter.split()] == forecasts


@pytest.mark.parametrize("series_name", ["numpy", "pandas", "pandas-index", "polars", "pyarrow"])
def test_split_date_end_is_midnight(mode: ModeType, series_name: str) -> None:
    """With `date` bounds and a series of datetimes, the period ends at midnight and not at the end of the day."""
    hourly = pd.Series(pd.date_range("2023-01-01", "2023-01-31", freq="h"))
    series: dict[str, IntoTimeSeries] = {
        "numpy": hourly.to_numpy(),
        "pandas": hourly,
        "pandas-index": pd.DatetimeIndex(hourly),
        "polars": pl.Series(hourly.tolist()),
        "pyarrow": pa.chunked_array([hourly.tolist()]),
    }
    ts = series[series_name]
    cv = TimeBasedSplit(frequency="days", train_size=10, forecast_horizon=5, mode=mode)

    splits = cv.split(np.arange(len(hourly)), time_series=ts, start_dt=date(2023, 1, 1), end_dt=date(2023, 1, 23))

    assert hourly[max(forecast.max() for _, forecast in splits)] == pd.Timestamp(2023, 1, 23)


def test_split_ends_in_repeated_hour(mode: ModeType, backend: Backend) -> None:
    """The splits include the latest row, also if the clock goes back and its local time occurs two times."""
    utc = pd.Series(pd.date_range("2023-10-26 01:30", "2023-10-29 01:30", freq="30min"))
    frame = nw.from_dict({"t": utc.to_numpy()}, backend=backend)
    aware = frame.select(nw.col("t").dt.replace_time_zone("UTC").dt.convert_time_zone("Europe/Rome"))["t"].to_native()
    cv = TimeBasedSplit(frequency="days", train_size=1, forecast_horizon=1, mode=mode)

    splits = cv.split(np.arange(len(utc)), time_series=aware)

    assert max(forecast.max() for _, forecast in splits if len(forecast)) == len(utc) - 1


ROME = ZoneInfo("Europe/Rome")

_CLOCK_CHANGE_PERIODS_UTC = {
    "spring": ("2023-03-25 20:00", "2023-03-26 06:00"),
    "autumn": ("2023-10-28 20:00", "2023-10-29 06:00"),
}
"""Periods in which the clock changes in `Europe/Rome`."""

_KWARGS_BY_INTERVAL: dict[str, CvKwargs] = {
    "30min": {"frequency": "minutes", "train_size": 120, "forecast_horizon": 30, "gap": 30},
    "15min": {"frequency": "minutes", "train_size": 60, "forecast_horizon": 30, "gap": 45},
    "1h": {"frequency": "hours", "train_size": 1, "forecast_horizon": 1},
}
"""The parameters of the splitter, for each interval between two rows."""


def _clock_change_series(
    start: str, end: str, interval: str, backend: Backend
) -> tuple[IntoTimeSeries, IntoTimeSeries]:
    """Return the same instants in UTC and in `Europe/Rome`."""
    frame = nw.from_dict({"t": pd.Series(pd.date_range(start, end, freq=interval)).to_numpy()}, backend=backend)
    # Use microseconds, because PyArrow gives a `pandas.Timestamp` for nanoseconds.
    frame = frame.select(nw.col("t").cast(nw.Datetime("us")).dt.replace_time_zone("UTC"))
    utc = frame["t"].to_native()
    rome = frame.select(nw.col("t").dt.convert_time_zone("Europe/Rome"))["t"].to_native()
    assert isinstance(utc, IntoArray)
    assert isinstance(rome, IntoArray)
    return utc, rome


def _rows_by_split(splits: Iterable[tuple[NDArray[np.int_], ...]]) -> list[list[list[int]]]:
    """Return the train rows and the forecast rows of each split."""
    return [[array.tolist() for array in arrays] for arrays in splits]


@pytest.mark.parametrize("season", list(_CLOCK_CHANGE_PERIODS_UTC))
@pytest.mark.parametrize("interval", list(_KWARGS_BY_INTERVAL))
def test_sub_daily_splits_match_utc(
    season: str, interval: str, backend: Backend, mode: ModeType, window: WindowType
) -> None:
    """A clock change has no effect on sub-daily splits."""
    utc, rome = _clock_change_series(*_CLOCK_CHANGE_PERIODS_UTC[season], interval, backend)
    index = np.arange(len(utc))
    kwargs: CvKwargs = {**_KWARGS_BY_INTERVAL[interval], "mode": mode, "window": window}
    cv = TimeBasedSplit(**kwargs)

    result = _rows_by_split(cv.split(index, time_series=rome))

    assert all(train and not set(train) & set(forecast) for train, forecast in result)
    assert result == _rows_by_split(cv.split(index, time_series=utc))
    assert _rows_by_split(TimeBasedCVSplitter(time_series=rome, **kwargs).split()) == result

    start, end = (
        pd.Timestamp(bound, tz="UTC").to_pydatetime().astimezone(ROME) for bound in _CLOCK_CHANGE_PERIODS_UTC[season]
    )
    assert _rows_by_split(cv.split(index, time_series=rome, start_dt=start, end_dt=end)) == result
    assert cv.n_splits_of(start_dt=start, end_dt=end) == len(result)

    for _, state in cv.split(index, time_series=rome, return_splitstate=True):
        for bound in (state.train_start, state.train_end, state.forecast_start, state.forecast_end):
            assert isinstance(bound, datetime)
            assert str(bound.tzinfo) == "Europe/Rome"


def test_sub_daily_end_before_repeated_hour(mode: ModeType, backend: Backend) -> None:
    """The splits stop at the first occurrence of an hour if `end_dt` is its end."""
    _, rome = _clock_change_series("2023-10-28 20:00", "2023-10-29 06:00", "30min", backend)
    end = datetime(2023, 10, 29, 2, 59, 59, 999_999, tzinfo=ROME, fold=0)
    cv = TimeBasedSplit(frequency="hours", train_size=1, forecast_horizon=3, mode=mode)

    forecasts = [forecast for _, forecast in _rows_by_split(cv.split(np.arange(21), time_series=rome, end_dt=end))]

    assert max(row for forecast in forecasts for row in forecast) == 9  # noqa: PLR2004


@pytest.mark.parametrize(("backend_name", "hours"), [("pandas", 24), ("polars", 23), ("pyarrow", 23)])
def test_daily_splits_keep_length_of_day(backend_name: Backend, hours: int) -> None:
    """A day is 24 hours for `pandas.Timestamp` bounds, and follows the local clock for `datetime` bounds."""
    _, rome = _clock_change_series("2023-03-24 23:00", "2023-03-29 22:00", "1h", backend_name)
    cv = TimeBasedSplit(frequency="days", train_size=1, forecast_horizon=1)

    _, forecast = next(cv.split(np.arange(len(rome)), time_series=rome))

    assert len(forecast) == hours


def test_monthly_splits_follow_local_clock(backend: Backend) -> None:
    """Monthly splits start at the same local time before and after a clock change."""
    _, rome = _clock_change_series("2023-01-31 23:00", "2023-05-31 22:00", "1h", backend)
    cv = TimeBasedSplit(frequency="months", train_size=1, forecast_horizon=1)

    splits = cv.split(np.arange(len(rome)), time_series=rome, return_splitstate=True)

    assert [state.forecast_start.isoformat() for _, state in splits] == [
        "2023-03-01T00:00:00+01:00",
        "2023-04-01T00:00:00+02:00",
        "2023-05-01T00:00:00+02:00",
        "2023-06-01T00:00:00+02:00",
    ]


def test_daily_splits_end_in_repeated_hour() -> None:
    """A daily split can start in a repeated hour, at a local time later than the end of the period."""
    _, rome = _clock_change_series("2023-10-27 00:30", "2023-10-29 01:15", "15min", "polars")
    cv = TimeBasedSplit(frequency="days", train_size=1, forecast_horizon=1)

    forecasts = [forecast for _, forecast in _rows_by_split(cv.split(np.arange(len(rome)), time_series=rome))]

    # The last split starts at the first 02:30, and the data ends at the second 02:15.
    assert forecasts == [list(range(96, 192)), [192, 193, 194, 195]]


def test_n_splits_of_repeated_hour() -> None:
    """`n_splits_of` checks the order of the instants, and not of the local times."""
    first_occurrence, second_occurrence = (
        datetime(2023, 10, 29, 2, 45, tzinfo=ROME, fold=0),
        datetime(2023, 10, 29, 2, 15, tzinfo=ROME, fold=1),
    )
    cv = TimeBasedSplit(frequency="minutes", train_size=10, forecast_horizon=10)

    assert cv.n_splits_of(start_dt=first_occurrence, end_dt=second_occurrence) == 3  # noqa: PLR2004
    with pytest.raises(ValueError, match=r"`start_dt` must be before `end_dt`."):
        cv.n_splits_of(start_dt=second_occurrence, end_dt=first_occurrence)


def test_daily_splits_start_in_repeated_hour(window: WindowType) -> None:
    """A train set cannot start at the first 02:20 if the period starts at the second 02:15."""
    start, end = datetime(2023, 10, 29, 2, 15, tzinfo=ROME, fold=1), datetime(2023, 10, 31, 2, 20, tzinfo=ROME)
    cv = TimeBasedSplit(frequency="days", train_size=1, forecast_horizon=1, window=window, mode="backward")

    assert cv.n_splits_of(start_dt=start, end_dt=end) == 0


def test_n_splits_of_bounds_of_different_types(base_kwargs: CvKwargs) -> None:
    """`n_splits_of` accepts bounds of different types without a time series."""
    cv = TimeBasedSplit(**base_kwargs)
    start, end = date(2023, 1, 1), datetime(2023, 1, 31)

    assert cv.n_splits_of(start_dt=start, end_dt=end) == cv.n_splits_of(start_dt=start_dt, end_dt=end_dt) > 0
    with pytest.raises(ValueError, match=r"`start_dt` must be before `end_dt`."):
        cv.n_splits_of(start_dt=end, end_dt=start)


def test_split_date_bound_timezone_aware(backend: Backend) -> None:
    """A `date` bound is midnight in the time zone of the series, also if the other bound has a different UTC offset."""
    cv = TimeBasedSplit(frequency="months", train_size=3, forecast_horizon=1, window="expanding")
    naive = pd.Series(pd.date_range("2023-01-01", "2023-07-01", freq="D"))
    frame = nw.from_dict({"t": naive.to_numpy()}, backend=backend)
    aware = frame.select(nw.col("t").dt.replace_time_zone("Europe/Rome"))["t"].to_native()

    _, state = next(cv.split(naive, time_series=naive, start_dt=date(2023, 1, 2), return_splitstate=True))
    assert state.train_start == pd.Timestamp(2023, 1, 2)

    _, state = next(
        cv.split(np.arange(len(naive)), time_series=aware, start_dt=date(2023, 1, 2), return_splitstate=True)
    )
    assert state.train_start == pd.Timestamp("2023-01-02", tz="Europe/Rome")


@pytest.mark.parametrize("tz", ["UTC", "Europe/Rome"])
def test_split_two_date_bounds_timezone_aware(backend: Backend, tz: str) -> None:
    """Two `date` bounds are midnight in the time zone of the series, also if there is a clock change between them."""
    naive = pd.Series(pd.date_range("2023-03-01", "2023-05-01", freq="D"))
    index = np.arange(len(naive))
    frame = nw.from_dict({"t": naive.to_numpy()}, backend=backend)
    aware_nw = frame.select(nw.col("t").dt.replace_time_zone(tz))["t"]
    aware = aware_nw.to_native()
    start, end = date(2023, 3, 20), date(2023, 4, 10)
    # Get the value from the series, because its type changes the length of a day.
    aware_start, aware_end = aware_nw.filter(((naive == pd.Timestamp(start)) | (naive == pd.Timestamp(end))).tolist())

    cv = TimeBasedSplit(frequency="weeks", train_size=1, forecast_horizon=1)
    result = list(cv.split(index, time_series=aware, start_dt=start, end_dt=end))
    expected = list(cv.split(index, time_series=aware, start_dt=aware_start, end_dt=aware_end))

    assert naive[result[0][0][0]] == pd.Timestamp(start)
    assert [[a.tolist() for a in arrays] for arrays in result] == [[a.tolist() for a in arrays] for arrays in expected]
    assert TimeBasedCVSplitter(
        frequency="weeks", train_size=1, forecast_horizon=1, time_series=aware, start_dt=start, end_dt=end
    ).get_n_splits() == len(result)


@pytest.mark.parametrize("series_name", [name for name in _TIME_SERIES if name != "pandas-object"])
@pytest.mark.parametrize(("frequency", "half_day"), [("hours", 12), ("minutes", 720), ("microseconds", 43_200_000_000)])
def test_date_bounds_sub_daily_frequency(series_name: str, frequency: FrequencyUnit, half_day: int) -> None:
    """With two `date` bounds, you can use units shorter than a day for each type of time series."""
    ts, start, end = _TIME_SERIES[series_name], date(2023, 1, 3), date(2023, 1, 6)
    cv = TimeBasedSplit(frequency=frequency, train_size=3 * half_day, forecast_horizon=half_day)

    splits = list(cv.split(np.arange(size), time_series=ts, start_dt=start, end_dt=end))

    assert [[array.tolist() for array in arrays] for arrays in splits] == [
        [[2, 3], []],
        [[3], [4]],
        [[3, 4], []],
        [[4], [5]],
    ]
    assert cv.n_splits_of(start_dt=start, end_dt=end) == len(splits)
    splitter = TimeBasedCVSplitter(
        frequency=frequency,
        train_size=3 * half_day,
        forecast_horizon=half_day,
        time_series=ts,
        start_dt=start,
        end_dt=end,
    )
    assert splitter.get_n_splits() == len(list(splitter.split())) == len(splits)


@pytest.mark.parametrize("bounds", [(date(2023, 1, 1), pd.NaT), (pd.NaT, date(2023, 1, 1)), (start_dt, pd.NaT)])
def test_n_splits_of_rejects_missing_bounds(base_kwargs: CvKwargs, bounds: tuple[date, date]) -> None:
    """A missing date is an error, and not a period without splits."""
    start, end = bounds
    with pytest.raises(TypeError, match="not `NaT`"):
        TimeBasedSplit(**base_kwargs).n_splits_of(start_dt=start, end_dt=end)


def test_n_splits_of_does_not_load_dask_with_both_bounds(base_kwargs: CvKwargs) -> None:
    """Dask does not calculate the time series if you give the two bounds."""
    dask_series = _ARRAY_CONSTRUCTORS[1](time_series.to_numpy())
    with patch.object(da.Array, "compute", autospec=True) as compute:
        assert TimeBasedSplit(**base_kwargs).n_splits_of(time_series=dask_series, start_dt=start_dt, end_dt=end_dt) > 0
    compute.assert_not_called()


# Tests for non-pandas backends: Polars and PyArrow


_BASE_CV_KWARGS: CvKwargs = {"frequency": "days", "train_size": 5, "forecast_horizon": 3, "gap": 0, "stride": 3}


class _BackendTestData(TypedDict):
    """The columns that `_make_test_data` returns, with types for the type checkers."""

    time: pd.DatetimeIndex
    x0: NDArray[np.float64]
    x1: NDArray[np.float64]
    y: NDArray[np.float64]


def _make_test_data() -> _BackendTestData:
    """Make the data for the tests with more than one library."""
    rng = np.random.default_rng(seed=99)
    dates = pd.date_range("2023-01-01", "2023-01-20", freq="D")
    n = len(dates)
    return {
        "time": dates,
        "x0": rng.normal(size=n),
        "x1": rng.normal(size=n),
        "y": rng.normal(size=n),
    }


def test_split_polars_preserves_types() -> None:
    """Tests that `split` returns Polars types for Polars data."""
    data = _make_test_data()
    df_pl = pl.DataFrame({"x0": data["x0"], "x1": data["x1"]})
    y_pl = pl.Series("y", data["y"])
    ts_pl = pl.Series("time", data["time"])

    cv = TimeBasedSplit(**_BASE_CV_KWARGS)

    for X_train, X_forecast, y_train, y_forecast in cv.split(df_pl, y_pl, time_series=ts_pl):
        assert isinstance(X_train, pl.DataFrame), f"Expected Polars DataFrame, got {type(X_train)}"
        assert isinstance(X_forecast, pl.DataFrame), f"Expected Polars DataFrame, got {type(X_forecast)}"
        assert isinstance(y_train, pl.Series), f"Expected Polars Series, got {type(y_train)}"
        assert isinstance(y_forecast, pl.Series), f"Expected Polars Series, got {type(y_forecast)}"

        assert X_train.shape[1] == df_pl.width
        assert X_forecast.shape[1] == df_pl.width
        assert len(y_train) == X_train.shape[0]
        assert len(y_forecast) == X_forecast.shape[0]
        assert X_train.shape[0] > 0
        break


def test_split_pyarrow_preserves_types() -> None:
    """Tests that `split` returns PyArrow types for PyArrow data."""
    data = _make_test_data()
    # Use `.tolist()`, because `pyarrow-stubs` accepts only `Sequence | Array` as values in `pa.table`. `ndarray` and
    # `DatetimeIndex` are correct at runtime, but the type checkers reject them.
    table_pa = pa.table({"x0": data["x0"].tolist(), "x1": data["x1"].tolist()})
    ts_pa = pa.table({"time": data["time"].to_list()})["time"]

    cv = TimeBasedSplit(**_BASE_CV_KWARGS)

    start_dt_ = data["time"].min()
    end_dt_ = data["time"].max()
    for X_train, X_forecast in cv.split(table_pa, time_series=ts_pa, start_dt=start_dt_, end_dt=end_dt_):
        assert isinstance(X_train, pa.Table), f"Expected PyArrow Table, got {type(X_train)}"
        assert isinstance(X_forecast, pa.Table), f"Expected PyArrow Table, got {type(X_forecast)}"

        assert X_train.num_columns == table_pa.num_columns
        assert X_forecast.num_columns == table_pa.num_columns
        assert X_train.num_rows > 0
        break


def test_split_polars_series_only() -> None:
    """Tests `split` with only one Polars Series."""
    data = _make_test_data()
    y_pl = pl.Series("y", data["y"])
    ts_pl = pl.Series("time", data["time"])

    cv = TimeBasedSplit(**_BASE_CV_KWARGS)

    for train, forecast in cv.split(y_pl, time_series=ts_pl):
        assert isinstance(train, pl.Series), f"Expected Polars Series, got {type(train)}"
        assert isinstance(forecast, pl.Series), f"Expected Polars Series, got {type(forecast)}"
        assert len(train) > 0
        break


def test_split_cross_backend_consistency() -> None:
    """Tests that pandas, Polars and PyArrow give the same number of rows in each split."""
    data = _make_test_data()
    cv = TimeBasedSplit(**_BASE_CV_KWARGS)

    start_dt_ = data["time"].min()
    end_dt_ = data["time"].max()

    ts_pd = pd.Series(data["time"])
    df_pd = pd.DataFrame({"x0": data["x0"], "x1": data["x1"]})
    y_pd = pd.Series(data["y"])

    df_pl = pl.DataFrame({"x0": data["x0"], "x1": data["x1"]})
    y_pl = pl.Series("y", data["y"])
    ts_pl = pl.Series("time", data["time"])

    # Use `.tolist()`, because `pyarrow-stubs` accepts only `Sequence | Array` as values in `pa.table`. `ndarray` and
    # `DatetimeIndex` are correct at runtime, but the type checkers reject them.
    table_pa = pa.table({"x0": data["x0"].tolist(), "x1": data["x1"].tolist()})
    ts_pa = pa.table({"time": data["time"].to_list()})["time"]

    pd_shapes = [(X_tr.shape[0], X_fc.shape[0]) for X_tr, X_fc, _, _ in cv.split(df_pd, y_pd, time_series=ts_pd)]

    pl_shapes = [(X_tr.shape[0], X_fc.shape[0]) for X_tr, X_fc, _, _ in cv.split(df_pl, y_pl, time_series=ts_pl)]

    pa_shapes = [
        (X_tr.num_rows, X_fc.num_rows)
        for X_tr, X_fc in cv.split(table_pa, time_series=ts_pa, start_dt=start_dt_, end_dt=end_dt_)
    ]

    assert pd_shapes == pl_shapes, f"Pandas vs Polars shape mismatch: {pd_shapes} != {pl_shapes}"
    assert pd_shapes == pa_shapes, f"Pandas vs PyArrow shape mismatch: {pd_shapes} != {pa_shapes}"
    assert len(pd_shapes) > 0


def test_split_polars_with_return_splitstate() -> None:
    """Tests `return_splitstate` with Polars."""
    data = _make_test_data()
    y_pl = pl.Series("y", data["y"])
    ts_pl = pl.Series("time", data["time"])

    cv = TimeBasedSplit(**_BASE_CV_KWARGS)
    all_splits = list(cv.split(y_pl, time_series=ts_pl, return_splitstate=True))

    assert len(all_splits) > 0
    for (train, forecast), split_state in all_splits:
        assert isinstance(train, pl.Series)
        assert isinstance(forecast, pl.Series)
        assert split_state.train_start <= split_state.train_end
        assert split_state.forecast_start <= split_state.forecast_end


def test_daily_splits_end_before_skipped_hour() -> None:
    """Backward daily splits keep the local time of the end, also if the clock goes forward at that time."""
    start, end = datetime(2023, 3, 23, tzinfo=ROME), datetime(2023, 3, 26, 1, 59, 59, 999_999, tzinfo=ROME)
    cv = TimeBasedSplit(frequency="days", train_size=1, forecast_horizon=1, mode="backward")

    assert [state.forecast_start.isoformat() for state in cv._splits_from_period(start, end)] == [
        "2023-03-25T02:00:00+01:00",
        "2023-03-24T02:00:00+01:00",
    ]
