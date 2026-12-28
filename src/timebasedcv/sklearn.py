from __future__ import annotations

import re
from importlib.metadata import version
from typing import TYPE_CHECKING

import numpy as np

from timebasedcv._typing import HasShape, NarwhalsArray
from timebasedcv.core import TimeBasedSplit
from timebasedcv.utils._backends import to_boundary, wrap_time_series

sklearn_version: str = version("scikit-learn")

if tuple(int(re.sub(r"\D", "", v)) for v in sklearn_version.split(".")) < (0, 19, 0):  # pragma: no cover
    msg: str = (
        f"scikit-learn>=0.19.0 is required for this module. Found version {sklearn_version}.\nInstall it with "
        "`python -m pip install scikit-learn>=0.19.0` or `python -m pip install timebasedcv[scikit-learn]`"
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
        TimeComparable,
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
        start_dt: The start of the time period. If provided, it is used in place of the `time_series.min()`.
        end_dt: The end of the time period. If provided,it is used in place of the `time_series.max()`.

    Raises:
        ValueError:
            - If `frequency` is not one of "days", "seconds", "microseconds", "milliseconds", "minutes", "hours",
            "weeks", "months" or "years".
            - If `window` is not one of "rolling" or "expanding".
            - If `mode` is not one of "forward" or "backward"
            - If `train_size`, `forecast_horizon`, `gap` or `stride` are not strictly positive.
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
        # `date` is the upper bound of `DateTimeLike` (`pd.Timestamp` <: `datetime` <: `date`),
        # so it describes the stored value without making the class generic.
        self.start_dt_: date | None = start_dt
        self.end_dt_: date | None = end_dt

        # Wrapped only for the length and boundary lookups below; `time_series_` keeps the caller's native object.
        time_series_ = wrap_time_series(time_series)
        self.size_: int = time_series_.shape[0]
        self.n_splits: int = self._compute_n_splits(time_series_)

    # `object`, not `Any`: scikit-learn calls this with whatever the user handed to `fit`, so anything at all may
    # arrive and the signature has to say so. It cannot be narrowed either, and not only for honesty: the base class is
    # unannotated, and pyrefly infers `DataFrame | list[str] | ndarray | spmatrix` for `X` from its body, which makes
    # any narrower override a genuine Liskov violation. `object` keeps the checkers quiet *and* is the truth.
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
        # The indices are numpy, and arrays from different libraries (e.g. dask) cannot be combined.
        time_series: IntoTimeSeries = (
            self.time_series_
            if isinstance(wrap_time_series(self.time_series_), NarwhalsArray)
            else np.asarray(self.time_series_)
        )

        yield from self.splitter.split(
            _indexes,
            time_series=time_series,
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

    def _compute_n_splits(self: Self, time_series: TimeComparable) -> int:
        """Computes number of splits just once in the init."""
        time_start = to_boundary(self.start_dt_ or time_series.min())
        time_end = to_boundary(self.end_dt_ or time_series.max())

        return self.splitter.n_splits_of(start_dt=time_start, end_dt=time_end)

    @staticmethod
    def _validate_split_args(
        size: int,
        **arrays: object,
    ) -> None:
        """Validates the arguments passed to the `split` and `get_n_splits` methods.

        The arguments arrive as `object` (see `split`), so the length check is guarded by an `isinstance` against the
        runtime-checkable `HasShape` protocol. That both narrows for the type checkers and states the runtime
        rule: `None`, or anything else carrying no `shape`, has no length to compare.
        """
        for name, array in arrays.items():
            if isinstance(array, HasShape) and array.shape[0] != size:
                msg = f"Invalid shape: {name}.shape[0]={array.shape[0]} doesn't match time_series.shape[0]={size}"
                raise ValueError(msg)
