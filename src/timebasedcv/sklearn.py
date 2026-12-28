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
    # The public `BaseCrossValidator` would not save the suppression: its abstract `get_n_splits` is inferred to return
    # `None`, so pyright rejects the override instead.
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


# scikit-learn ships no type information, so the base class is `Any`.
class TimeBasedCVSplitter(_BaseKFold):  # type: ignore[misc,no-any-unimported]
    """The `TimeBasedCVSplitter` is a scikit-learn compatible CV Splitter that generates splits based on time values.

    The number of sample in each split is independent of the number of splits but based purely on the timestamp of the
    sample.

    In order to achieve such behaviour we include the arguments of
    [`TimeBasedSplit.split()`][timebasedcv.core.TimeBasedSplit.split] method (namely `time_series`, `start_dt` and
    `end_dt`) in the constructor (a.k.a. `__init__` method) and store the for future use in its `split` and
    `get_n_splits` methods.

    In this way we can restrict the arguments of `split` and `get_n_splits` to the arrays to split (i.e. `X`, `y` and
    `groups`), which are the only arguments required by scikit-learn CV Splitters.

    Arguments:
        frequency: The frequency (or time unit) of the time series. Must be one of "days", "seconds", "microseconds",
            "milliseconds", "minutes", "hours", "weeks", "months" or "years". Each maps to an offset built with
            `relativedelta` from the python `dateutil` library. Note that `relativedelta` has no `milliseconds`
            argument, so that unit is expressed as the equivalent number of microseconds.
        train_size: Defines the minimum number of time units required to be in the train set.
        forecast_horizon: Specifies the number of time units to forecast.
        time_series: The 1-dimensional series of date-like values used to build the boolean masks. It is not required
            to be sorted. Any eager series narwhals supports (`pandas`, `polars`, `pyarrow`) is accepted, as is a
            `numpy` or `dask` array of datetimes. Anything else must support `.min()`, `.max()`, `.shape`, elementwise
            comparison against a date-like scalar, and `&` between the resulting masks.
        gap: Sets the number of time units to skip between the end of the train set and the start of the forecast set.
        stride: How many time unit to move forward after each split. If `None` (or set to 0), the stride is equal to the
            `forecast_horizon` quantity.
        window: The type of window to use, either "rolling" or "expanding".
        mode: Determines in which orders the splits are generated, either "forward" (start to end) or "backward"
            (end to start).
        start_dt: The start of the time period (included). If provided, it is used in place of `time_series.min()`.
        end_dt: The end of the time period (included). If provided, it is used in place of `time_series.max()`.

    Raises:
        ValueError:
            - If `frequency` is not one of "days", "seconds", "microseconds", "milliseconds", "minutes", "hours",
            "weeks", "months" or "years".
            - If `window` is not one of "rolling" or "expanding".
            - If `mode` is not one of "forward" or "backward"
            - If `gap` or `stride` is negative, or `train_size` or `forecast_horizon` are not strictly positive.
        TypeError: If `train_size`, `forecast_horizon`, `gap` or `stride` are not of type `int`.

    Examples:
        ```python
        import pandas as pd
        import numpy as np

        from sklearn.linear_model import Ridge
        from sklearn.model_selection import RandomizedSearchCV

        from timebasedcv.sklearn import TimeBasedCVSplitter

        start_dt = pd.Timestamp(2023, 1, 1)
        end_dt = pd.Timestamp(2023, 1, 31)

        time_series = pd.Series(pd.date_range(start_dt, end_dt, freq="D"))
        size = len(time_series)

        df = pd.DataFrame(data=np.random.randn(size, 2), columns=["a", "b"])

        X, y = df[["a", "b"]], df[["a", "b"]].sum(axis=1)

        cv = TimeBasedCVSplitter(
            frequency="days",
            train_size=7,
            forecast_horizon=11,
            gap=0,
            stride=1,
            window="rolling",
            time_series=time_series,
            start_dt=start_dt,
            end_dt=end_dt,
        )

        param_grid = {
            "alpha": np.linspace(0.1, 2, 10),
            "fit_intercept": [True, False],
            "positive": [True, False],
        }

        random_search_cv = RandomizedSearchCV(
            estimator=Ridge(),
            param_distributions=param_grid,
            cv=cv,
            n_jobs=-1,
        ).fit(X, y)
        ```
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

    # pyright infers `LiteralString` for the untyped scikit-learn method.
    def __repr__(self: Self) -> str:  # pyright: ignore[reportIncompatibleMethodOverride]
        """Show the splitter settings, which the scikit-learn `__repr__` prints as `None`."""
        return f"{type(self).__name__}({self.splitter!r}, start_dt_ = {self.start_dt_}, end_dt_ = {self.end_dt_})"

    # `object` as scikit-learn passes whatever the user gave to `fit`.
    def split(
        self: Self,
        X: object = None,
        y: object = None,
        groups: object = None,
    ) -> Generator[tuple[NDArray[np.intp], NDArray[np.intp]], None, None]:
        """Generates integer indices corresponding to train and test sets.

        Arguments:
            X: Optional input features array.
            y: Optional target variable array.
            groups: Optional array containing group labels for the samples.

        Returns:
            A generator that yields tuples of train and test indices.

        Raises:
            ValueError: If the input arrays have incompatible lengths with reference `time_series`.

        """
        self._validate_split_args(self.size_, X=X, y=y, groups=groups)

        _indexes: NDArray[np.intp] = np.arange(self.size_, dtype=np.intp)

        yield from self.splitter.split(
            _indexes,
            time_series=load_if_dask(self.time_series_),  # The indices are numpy, which cannot be mixed with dask.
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
        """Returns the number of splits that can be generated from the instance.

        Arguments:
            X: Unused, exists for compatibility, checked if not None.
            y: Unused, exists for compatibility, checked if not None.
            groups: Unused, exists for compatibility, checked if not None.

        Returns:
            The number of splits that can be generated from `time_series`.
        """
        self._validate_split_args(self.size_, X=X, y=y, groups=groups)
        return self.n_splits

    @staticmethod
    def _validate_split_args(
        size: int,
        **arrays: object,
    ) -> None:
        """Check that every array with a `shape` or a length has length `size`."""
        for name, array in arrays.items():
            # `shape` first, as scipy sparse matrices refuse `len()`.
            if isinstance(array, HasShape):
                length = array.shape[0] if array.shape else None
            elif isinstance(array, Sized):
                length = len(array)
            else:
                continue

            if length != size:
                msg = f"Invalid shape: {name} has length {length}, but time_series has length {size}"
                raise ValueError(msg)
