from __future__ import annotations

import re
from collections.abc import Sized
from importlib.metadata import version
from typing import TYPE_CHECKING

import numpy as np

from timebasedcv._typing import HasShape
from timebasedcv.core import TimeBasedSplit
from timebasedcv.utils._backends import load_if_dask, wrap_time_series

sklearn_version: str = version("scikit-learn")

if tuple(int(re.sub(r"\D", "", v)) for v in sklearn_version.split(".")) < (1, 0, 2):  # pragma: no cover
    msg: str = (
        f"scikit-learn>=1.0.2 is required for this module. Found version {sklearn_version}.\nInstall it with "
        "`python -m pip install scikit-learn>=1.0.2` or `python -m pip install timebasedcv[scikit-learn]`"
    )
    raise ImportError(msg)
else:  # pragma: no cover
    # The public `BaseCrossValidator` also needs a suppression. Pyright infers that its abstract `get_n_splits` returns
    # `None`, and thus rejects the override.
    from sklearn.model_selection._split import _BaseKFold  # pyright: ignore[reportPrivateUsage]


if TYPE_CHECKING:  # pragma: no cover
    from collections.abc import Generator
    from datetime import date

    from numpy.typing import NDArray
    from typing_extensions import Self

    from timebasedcv._typing import (
        DateTimeLike,
        FrequencyUnit,
        IntoTimeSeries,
        ModeType,
        WindowType,
    )


__all__ = ("TimeBasedCVSplitter",)


# scikit-learn has no type information, so the base class is `Any`.
class TimeBasedCVSplitter(_BaseKFold):  # type: ignore[misc,no-any-unimported]
    """Split data by time period, with the interface of a scikit-learn CV splitter.

    A scikit-learn splitter accepts only `X`, `y` and `groups` in its `split` and `get_n_splits` methods. Thus, you give
    `time_series`, `start_dt` and `end_dt` to the constructor.

    The splits are the same as the splits of [`TimeBasedSplit`][timebasedcv.core.TimeBasedSplit].

    Arguments:
        frequency: The time unit. Must be one of "days", "seconds", "microseconds", "milliseconds", "minutes", "hours",
            "weeks", "months" or "years".
        train_size: The minimum number of time units in the train set.
        forecast_horizon: The number of time units in the forecast set.
        time_series: The date or datetime of each sample, in one dimension. It is not necessary to sort it. The type can
            be a `pandas`, `polars` or `pyarrow` series, or a `numpy` or `dask` array. Other types must have `.min()`,
            `.max()` and `.shape`. They must also support comparison with a date, and `&` between the masks.
        gap: The number of time units between the end of the train set and the start of the forecast set.
        stride: The number of time units between two splits. `None` and 0 use the value of `forecast_horizon`.
        window: The type of window, "rolling" or "expanding".
        mode: The direction of the splits, "forward" (start to end) or "backward" (end to start).
        start_dt: The start of the period (included). The default is `time_series.min()`.
        end_dt: The end of the period (included). The default is `time_series.max()`.

    Raises:
        ValueError:
            - If `frequency`, `window` or `mode` is not one of the permitted values.
            - If `gap` or `stride` is negative.
            - If `train_size` or `forecast_horizon` is not 1 or more.
        TypeError: If `train_size`, `forecast_horizon`, `gap` or `stride` is not an `int`.

    Examples:
        >>> import numpy as np
        >>> import pandas as pd
        >>> from sklearn.linear_model import Ridge
        >>> from sklearn.model_selection import cross_val_score
        >>> from timebasedcv.sklearn import TimeBasedCVSplitter
        >>> time_series = pd.Series(pd.date_range("2023-01-01", "2023-01-31", freq="D"))
        >>> X = pd.DataFrame({"a": np.arange(31.0)})
        >>> y = 2 * X["a"]
        >>> cv = TimeBasedCVSplitter(frequency="days", train_size=10, forecast_horizon=7, time_series=time_series)
        >>> print(cv.get_n_splits())
        3
        >>> print(cross_val_score(Ridge(), X, y, cv=cv).round(1))
        [1. 1. 1.]
    """

    def __init__(  # noqa: PLR0913
        self: Self,
        *,
        frequency: FrequencyUnit,
        train_size: int,
        forecast_horizon: int,
        time_series: IntoTimeSeries,
        gap: int = 0,
        stride: int | None = None,
        window: WindowType = "rolling",
        mode: ModeType = "forward",
        start_dt: DateTimeLike | None = None,
        end_dt: DateTimeLike | None = None,
    ) -> None:
        self.splitter: TimeBasedSplit = TimeBasedSplit(
            frequency=frequency,
            train_size=train_size,
            forecast_horizon=forecast_horizon,
            gap=gap,
            stride=stride,
            window=window,
            mode=mode,
        )

        self.time_series_ = time_series
        self.start_dt_: date | None = start_dt
        self.end_dt_: date | None = end_dt

        self.size_: int = len(wrap_time_series(time_series))
        self.n_splits: int = self.splitter.n_splits_of(time_series=time_series, start_dt=start_dt, end_dt=end_dt)

    # pyright infers `LiteralString` for the scikit-learn method, which has no types.
    def __repr__(self: Self) -> str:  # pyright: ignore[reportIncompatibleMethodOverride]
        """Show the settings of the splitter. The scikit-learn `__repr__` shows `None` for them."""
        return f"{type(self).__name__}({self.splitter!r}, start_dt_ = {self.start_dt_}, end_dt_ = {self.end_dt_})"

    # The type is `object` because scikit-learn gives this method the inputs of `fit`, which can have any type.
    def split(
        self: Self,
        X: object = None,
        y: object = None,
        groups: object = None,
    ) -> Generator[tuple[NDArray[np.intp], NDArray[np.intp]], None, None]:
        """Return the train and forecast indices of each split.

        Arguments:
            X: The features. Optional, used only to check the length.
            y: The target. Optional, used only to check the length.
            groups: The group of each sample. Optional, used only to check the length.

        Returns:
            A generator with the train indices and the forecast indices of each split.

        Raises:
            ValueError: If the length of an input is different from the length of `time_series`.
        """
        self._validate_split_args(self.size_, X=X, y=y, groups=groups)

        _indexes: NDArray[np.intp] = np.arange(self.size_, dtype=np.intp)

        yield from self.splitter.split(
            _indexes,
            time_series=load_if_dask(self.time_series_),  # The indices are numpy, and you cannot mix numpy and dask.
            start_dt=self.start_dt_,
            end_dt=self.end_dt_,
            return_splitstate=False,
        )

    def get_n_splits(
        self: Self,
        X: object = None,
        y: object = None,
        groups: object = None,
    ) -> int:
        """Return the number of splits.

        Arguments:
            X: The features. Optional, used only to check the length.
            y: The target. Optional, used only to check the length.
            groups: The group of each sample. Optional, used only to check the length.

        Returns:
            The number of splits.

        Raises:
            ValueError: If the length of an input is different from the length of `time_series`.
        """
        self._validate_split_args(self.size_, X=X, y=y, groups=groups)
        return self.n_splits

    @staticmethod
    def _validate_split_args(
        size: int,
        **arrays: object,
    ) -> None:
        """Check that each array with a `shape` or a length has the length `size`."""
        for name, array in arrays.items():
            # Use `shape` first, because `len()` fails for scipy sparse matrices.
            if isinstance(array, HasShape):
                length = array.shape[0] if array.shape else None
            elif isinstance(array, Sized):
                length = len(array)
            else:
                continue

            if length != size:
                msg = f"Invalid shape: {name} has length {length}, but time_series has length {size}"
                raise ValueError(msg)
