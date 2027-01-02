from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta
from itertools import pairwise
from typing import TYPE_CHECKING, Generic

from dateutil.relativedelta import relativedelta
from narwhals.dependencies import get_pandas

from timebasedcv._typing import DateTimeLike
from timebasedcv.utils._backends import to_time_zone, to_utc

if TYPE_CHECKING:  # pragma: no cover
    from typing_extensions import Self


def _shift_date(value: DateTimeLike, delta: timedelta | relativedelta) -> DateTimeLike:
    """Add `delta` to `value` in UTC, except the days and longer units of a `relativedelta`."""
    if not isinstance(value, datetime) or value.tzinfo is None:
        return value + delta

    time_zone = value.tzinfo
    elapsed_delta = delta
    if isinstance(delta, relativedelta):
        # `dateutil` applies the weekday after the hours, so do not separate them.
        if delta.weekday is not None:
            return value + delta
        elapsed_delta = relativedelta(
            hours=delta.hours, minutes=delta.minutes, seconds=delta.seconds, microseconds=delta.microseconds
        )
        # All additions remove `fold`, also the addition of an empty `relativedelta`.
        if calendar_delta := delta - elapsed_delta:
            value += calendar_delta
    return to_time_zone(to_utc(value) + elapsed_delta, time_zone) if elapsed_delta else value


@dataclass(frozen=True, slots=True)
class SplitState(Generic[DateTimeLike]):
    """The four dates of a split: the start and the end of the train set and of the forecast set.

    The class checks the type and the order of the dates. Its properties give the length of each part of the split.

    Arguments:
        train_start: The start of the train set (included).
        train_end: The end of the train set (not included).
        forecast_start: The start of the forecast set (included).
        forecast_end: The end of the forecast set (not included).

    Raises:
        TypeError: If the dates do not all have the same type: `datetime`, `date` or `pd.Timestamp`.
        ValueError: If the dates are not in chronological order.
    """

    train_start: DateTimeLike
    train_end: DateTimeLike
    forecast_start: DateTimeLike
    forecast_end: DateTimeLike

    def __post_init__(self: Self) -> None:
        """Validate the type and the order of the dates."""
        # Validate types
        # Keep the same order as `__slots__`. Do not use `getattr`, because it returns `Any`.
        _slots = self.__slots__
        _values = (self.train_start, self.train_end, self.forecast_start, self.forecast_end)
        _types = tuple(type(_value) for _value in _values)

        pd = get_pandas()

        if not (
            all(_type is datetime for _type in _types)
            or all(_type is date for _type in _types)
            or (pd is not None and all(_type is pd.Timestamp for _type in _types))
        ):
            # cfr: https://stackoverflow.com/questions/16991948/detect-if-a-variable-is-a-datetime-object
            msg = "All attributes must be of type `datetime`, `date` or `pd.Timestamp`."
            raise TypeError(msg)

        # Validate order
        _ordered = tuple(earlier <= later for earlier, later in pairwise(map(to_utc, _values)))

        if not all(_ordered):
            _error_msg = "\n".join(
                f"{s1}({v1}) is greater than {s2}({v2})"
                for (s1, s2), (v1, v2), is_ordered in zip(pairwise(_slots), pairwise(_values), _ordered, strict=True)
                if not is_ordered
            )
            msg = f"`{'`, `'.join(_slots)}` must be ordered. Found:\n{_error_msg}"
            raise ValueError(msg)

    @property
    def train_length(self: Self) -> relativedelta:
        """Return the time between `train_start` and `train_end`.

        Returns:
            The length of the train set, as a `relativedelta`.
        """
        return relativedelta(self.train_end, self.train_start)

    @property
    def forecast_length(self: Self) -> relativedelta:
        """Return the time between `forecast_start` and `forecast_end`.

        Returns:
            The length of the forecast set, as a `relativedelta`.
        """
        return relativedelta(self.forecast_end, self.forecast_start)

    @property
    def gap_length(self: Self) -> relativedelta:
        """Return the time between `train_end` and `forecast_start`.

        Returns:
            The length of the gap, as a `relativedelta`.
        """
        return relativedelta(self.forecast_start, self.train_end)

    @property
    def total_length(self: Self) -> relativedelta:
        """Return the time between `train_start` and `forecast_end`.

        Returns:
            The length of the split, as a `relativedelta`.
        """
        return relativedelta(self.forecast_end, self.train_start)

    def __add__(self: Self, delta: timedelta | relativedelta) -> Self:
        """Add `delta` to each date.

        A `timedelta` is elapsed time, so one day is 24 hours. In a `relativedelta`, only hours and smaller units are.
        """
        return replace(
            self,
            train_start=_shift_date(self.train_start, delta),
            train_end=_shift_date(self.train_end, delta),
            forecast_start=_shift_date(self.forecast_start, delta),
            forecast_end=_shift_date(self.forecast_end, delta),
        )

    def __sub__(self: Self, delta: timedelta | relativedelta) -> Self:
        """Subtract `delta` from each date, with the same rules as an addition."""
        return self + -delta
