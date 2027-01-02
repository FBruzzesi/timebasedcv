from __future__ import annotations

import copy
import pickle
from datetime import date, datetime, timedelta
from typing import TYPE_CHECKING, Any, TypeAlias
from zoneinfo import ZoneInfo

import pandas as pd
import pytest
from dateutil.relativedelta import MO, relativedelta

from timebasedcv.splitstate import SplitState

if TYPE_CHECKING:
    from contextlib import AbstractContextManager

ROME = ZoneInfo("Europe/Rome")

DateTimeValue: TypeAlias = date
"""A concrete date-like boundary accepted by `SplitState`.

Spelled as `date` rather than `datetime | date | pd.Timestamp`: `pd.Timestamp` is a subclass of `datetime`, which is a
subclass of `date`, so `date` already describes all three.
"""


@pytest.mark.parametrize(
    ("train_start", "train_end", "forecast_start", "forecast_end"),
    [
        (
            datetime(2023, 1, 1, 0),
            datetime(2023, 1, 31, 0),
            datetime(2023, 2, 1, 0),
            datetime(2023, 2, 28, 0),
        ),
        (
            date(2023, 1, 1),
            date(2023, 1, 31),
            date(2023, 2, 1),
            date(2023, 2, 28),
        ),
        (
            pd.Timestamp(2023, 1, 1),
            pd.Timestamp(2023, 1, 31),
            pd.Timestamp(2023, 2, 1),
            pd.Timestamp(2023, 2, 28),
        ),
        (
            pd.Timestamp(2023, 1, 1, 0),
            pd.Timestamp(2023, 1, 31, 0),
            pd.Timestamp(2023, 2, 1, 0),
            pd.Timestamp(2023, 2, 28, 0),
        ),
    ],
)
@pytest.mark.parametrize(
    ("expected_train_len", "expected_forecast_len", "expected_gap_len", "expected_total_len"),
    [(relativedelta(days=30), relativedelta(days=27), relativedelta(days=1), relativedelta(months=1, days=27))],
)
def test_splitstate_valid(  # noqa: PLR0913, PLR0917
    train_start: DateTimeValue,
    train_end: DateTimeValue,
    forecast_start: DateTimeValue,
    forecast_end: DateTimeValue,
    expected_train_len: relativedelta,
    expected_forecast_len: relativedelta,
    expected_gap_len: relativedelta,
    expected_total_len: relativedelta,
) -> None:
    """Test the SplitState class with different types of dates."""
    split_state = SplitState(
        train_start=train_start,
        train_end=train_end,
        forecast_start=forecast_start,
        forecast_end=forecast_end,
    )

    assert split_state.train_length == expected_train_len
    assert split_state.forecast_length == expected_forecast_len
    assert split_state.gap_length == expected_gap_len
    assert split_state.total_length == expected_total_len


@pytest.mark.parametrize(
    ("train_start", "context"),
    [
        (date(2023, 1, 1), pytest.raises(TypeError, match="All attributes must be of type")),
        (pd.Timestamp(2023, 1, 1), pytest.raises(TypeError, match="All attributes must be of type")),
        ("2023-01-01", pytest.raises(TypeError, match="All attributes must be of type")),
        (
            datetime(2023, 2, 1),
            pytest.raises(
                ValueError,
                match="`train_start`, `train_end`, `forecast_start`, `forecast_end` must be ordered",
            ),
        ),
    ],
)
def test_splitstate_invalid(
    train_start: DateTimeValue | str,
    context: AbstractContextManager[object],
) -> None:
    """Test the SplitState class with mixed types, or with dates in the incorrect order."""
    # Use `dict[str, Any]`, because `train_start` has an incorrect type. The runtime validation must reject it.
    kwargs: dict[str, Any] = {
        "train_start": train_start,
        "train_end": datetime(2023, 1, 31),
        "forecast_start": datetime(2023, 2, 1),
        "forecast_end": datetime(2023, 2, 28),
    }
    with context:
        SplitState(**kwargs)


def test_splitstate_repeated_hour() -> None:
    """`SplitState` checks the order of the instants, and not of the local times."""
    start, end = datetime(2023, 10, 28, tzinfo=ROME), datetime(2023, 10, 30, tzinfo=ROME)
    first_occurrence = datetime(2023, 10, 29, 2, 45, tzinfo=ROME, fold=0)
    second_occurrence = datetime(2023, 10, 29, 2, 15, tzinfo=ROME, fold=1)

    assert SplitState(start, first_occurrence, second_occurrence, end).forecast_start is second_occurrence
    with pytest.raises(ValueError, match="must be ordered"):
        SplitState(start, second_occurrence, first_occurrence, end)


def test_splitstate_pickle_and_copy() -> None:
    """You can pickle and copy a `SplitState`, although it is frozen and has slots."""
    split_state = SplitState(date(2023, 1, 1), date(2023, 1, 31), date(2023, 2, 1), date(2023, 2, 28))

    assert pickle.loads(pickle.dumps(split_state)) == split_state  # noqa: S301
    assert copy.copy(split_state) == split_state
    assert copy.deepcopy(split_state) == split_state


def test_splitstate_add() -> None:
    """Tests SplitState.__add__."""
    split_state = SplitState(
        train_start=datetime(2023, 1, 1, 0),
        train_end=datetime(2023, 1, 31, 0),
        forecast_start=datetime(2023, 2, 1, 0),
        forecast_end=datetime(2023, 2, 28, 0),
    )

    delta = relativedelta(days=1)
    expected_split_state = SplitState(
        train_start=datetime(2023, 1, 2, 0),
        train_end=datetime(2023, 2, 1, 0),
        forecast_start=datetime(2023, 2, 2, 0),
        forecast_end=datetime(2023, 3, 1, 0),
    )

    result = split_state + delta

    assert result.train_start == expected_split_state.train_start
    assert result.train_end == expected_split_state.train_end
    assert result.forecast_start == expected_split_state.forecast_start
    assert result.forecast_end == expected_split_state.forecast_end


def test_splitstate_sub() -> None:
    """Tests SplitState.__sub__."""
    split_state = SplitState(
        train_start=datetime(2023, 1, 2, 0),
        train_end=datetime(2023, 2, 1, 0),
        forecast_start=datetime(2023, 2, 2, 0),
        forecast_end=datetime(2023, 3, 1, 0),
    )

    delta = relativedelta(days=1)
    expected_split_state = SplitState(
        train_start=datetime(2023, 1, 1, 0),
        train_end=datetime(2023, 1, 31, 0),
        forecast_start=datetime(2023, 2, 1, 0),
        forecast_end=datetime(2023, 2, 28, 0),
    )

    result = split_state - delta

    assert result.train_start == expected_split_state.train_start
    assert result.train_end == expected_split_state.train_end
    assert result.forecast_start == expected_split_state.forecast_start
    assert result.forecast_end == expected_split_state.forecast_end


@pytest.mark.parametrize("date_type", [datetime, pd.Timestamp])
@pytest.mark.parametrize(
    "delta", [timedelta(minutes=75), relativedelta(minutes=75), relativedelta(hours=1, minutes=15)]
)
def test_splitstate_shift_by_hours(date_type: type[datetime], delta: timedelta | relativedelta) -> None:
    """A shift by hours or smaller units follows elapsed time."""
    start, middle, end = (
        date_type.fromisoformat(f"2023-03-26T{time}:00+01:00").astimezone(ROME) for time in ("00:45", "01:15", "01:45")
    )
    split_state = SplitState(start, middle, middle, end)

    shifted = split_state + delta

    assert type(shifted.train_start) is date_type
    assert shifted.train_start.isoformat() == "2023-03-26T03:00:00+02:00"
    assert shifted.forecast_start.isoformat() == "2023-03-26T03:30:00+02:00"
    assert shifted.forecast_end.isoformat() == "2023-03-26T04:00:00+02:00"
    assert shifted - delta == split_state


@pytest.mark.parametrize(
    ("delta", "expected"),
    [
        (timedelta(days=1), "2023-03-26T13:00:00+02:00"),
        (timedelta(hours=24), "2023-03-26T13:00:00+02:00"),
        (relativedelta(days=1), "2023-03-26T12:00:00+02:00"),
        (relativedelta(hours=24), "2023-03-26T12:00:00+02:00"),  # `relativedelta` converts 24 hours to one day.
        (relativedelta(days=1, hours=2), "2023-03-26T14:00:00+02:00"),
        (relativedelta(months=1), "2023-04-25T12:00:00+02:00"),
    ],
)
def test_splitstate_shift_by_days(delta: timedelta | relativedelta, expected: str) -> None:
    """A day of a `timedelta` is 24 hours, and a day of a `relativedelta` follows the local clock."""
    noon = datetime(2023, 3, 25, 12, tzinfo=ROME)

    assert (SplitState(noon, noon, noon, noon) + delta).train_start.isoformat() == expected


@pytest.mark.parametrize("delta", [timedelta(minutes=10), relativedelta(minutes=10)])
def test_splitstate_shift_in_repeated_hour(delta: timedelta | relativedelta) -> None:
    """A shift does not move a date from the second occurrence of an hour to the first one."""
    second_occurrence = datetime(2023, 10, 29, 2, 15, tzinfo=ROME, fold=1)
    split_state = SplitState(second_occurrence, second_occurrence, second_occurrence, second_occurrence)

    assert (split_state + delta).train_start.isoformat() == "2023-10-29T02:25:00+01:00"
    assert (split_state - delta).train_start.isoformat() == "2023-10-29T02:05:00+01:00"


@pytest.mark.parametrize("date_type", [datetime, pd.Timestamp])
def test_splitstate_shift_to_weekday(date_type: type[datetime]) -> None:
    """A shift applies the weekday after the hours, as `dateutil` does."""
    sunday = date_type.fromisoformat("2023-06-18T22:00:00+02:00").astimezone(ROME)
    split_state = SplitState(sunday, sunday, sunday, sunday)

    shifted = split_state + relativedelta(hours=5, weekday=MO)

    assert shifted.train_start.isoformat() == "2023-06-19T03:00:00+02:00"
