from __future__ import annotations

import copy
import pickle
from datetime import date, datetime
from typing import TYPE_CHECKING, Any, TypeAlias

import pandas as pd
import pytest
from dateutil.relativedelta import relativedelta

from timebasedcv.splitstate import SplitState

if TYPE_CHECKING:
    from contextlib import AbstractContextManager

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
    """Test the SplitState class with different input values types."""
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
    """Test the SplitState class with mixed input values types or unordered datetypes."""
    # `dict[str, Any]` on purpose: `train_start` is deliberately mistyped, which is what the runtime validation rejects.
    kwargs: dict[str, Any] = {
        "train_start": train_start,
        "train_end": datetime(2023, 1, 31),
        "forecast_start": datetime(2023, 2, 1),
        "forecast_end": datetime(2023, 2, 28),
    }
    with context:
        SplitState(**kwargs)


def test_splitstate_pickle_and_copy() -> None:
    """A `SplitState` can be sent to another process and copied, despite being frozen and slotted."""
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
