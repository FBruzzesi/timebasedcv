from __future__ import annotations

from datetime import date, datetime
from typing import TYPE_CHECKING, Any, Literal, Protocol, TypeAlias, TypeVar, runtime_checkable

if TYPE_CHECKING:
    import narwhals.stable.v2 as nw
    import numpy as np
    from numpy.typing import NDArray
    from typing_extensions import Never, Self
    from typing_extensions import TypeVar as TypeVarWithDefault

__all__ = (
    "BoolMask",
    "DateTimeLike",
    "FrequencyUnit",
    "HasShape",
    "IntoArray",
    "IntoTimeSeries",
    "Mask",
    "MaskIndexable",
    "ModeType",
    "NarwhalsArray",
    "PytzTimezone",
    "TimeComparable",
    "WindowType",
)

# `Any` is mostly used for parameters that implementers type too narrowly: numpy's `__ge__`, for instance, does not
# declare that it accepts a `date`.

if TYPE_CHECKING:
    # The default makes `split` return `SplitState[date]` when no bound is given. At runtime it requires Python 3.13.
    DateTimeLike = TypeVarWithDefault("DateTimeLike", bound=date, default=date)
else:
    DateTimeLike = TypeVar("DateTimeLike", bound=date)
"""A `date`, or one of its subclasses `datetime` and `pd.Timestamp`.

Not constrained to the three types, as that makes it `Any` for users without `pandas` installed.
"""

FrequencyUnit: TypeAlias = Literal[
    "days", "seconds", "microseconds", "milliseconds", "minutes", "hours", "weeks", "months", "years"
]
WindowType: TypeAlias = Literal["rolling", "expanding"]
ModeType: TypeAlias = Literal["forward", "backward"]


@runtime_checkable
class BoolMask(Protocol):
    """The result of comparing a time series against a boundary."""

    def __and__(self, other: Self, /) -> BoolMask: ...


@runtime_checkable
class HasShape(Protocol):
    """Anything exposing a `shape`, including objects that cannot be indexed such as `scipy.sparse.coo_matrix`."""

    @property
    def shape(self) -> tuple[int, ...]: ...


@runtime_checkable
class IntoArray(Protocol):
    """Anything accepted as an array to split: sized and indexable.

    Covers `pandas`/`polars`/`pyarrow` frames and series, `numpy` and `dask` arrays. The rest is validated at runtime.

    Narwhals' own `IntoSeries` is not used as pyrefly rejects pandas, polars and pyarrow series for it.
    """

    def __len__(self) -> int: ...

    # `Never` accepts implementers with any key type.
    def __getitem__(self, key: Never, /) -> object: ...


Mask: TypeAlias = "nw.Series[Any] | NDArray[np.bool_]"
"""The rows to select: a narwhals series if the time series is one, otherwise a numpy array."""

IntoTimeSeries: TypeAlias = IntoArray
"""Anything accepted as the reference time series.

Must also be 1-dimensional, which is checked at runtime. `pyarrow.ChunkedArray` has no `shape`, `min` or `max`, so they
cannot be required here.
"""


@runtime_checkable
class MaskIndexable(Protocol):
    """An array that can be sliced by a boolean mask, such as a `numpy` or `dask` array."""

    @property
    def shape(self) -> tuple[int, ...]: ...

    def __len__(self) -> int: ...

    def __getitem__(self, mask: NDArray[np.bool_], /) -> IntoArray: ...


@runtime_checkable
class TimeComparable(Protocol):
    """A 1-dimensional array of date-like values that can be compared against a scalar boundary."""

    @property
    def shape(self) -> tuple[int, ...]: ...

    def __len__(self) -> int: ...

    # The type depends on the backend: `timebasedcv.utils._backends.to_boundary` converts it to a date.
    def min(self) -> object: ...

    def max(self) -> object: ...

    def __ge__(self, other: Any, /) -> BoolMask: ...

    def __lt__(self, other: Any, /) -> BoolMask: ...


@runtime_checkable
class NarwhalsArray(Protocol):
    """A narwhals dataframe or series.

    A protocol as `nw.DataFrame[Any].to_native()` returns `Any`. Only narwhals objects have a `to_native` method.
    """

    # `Any` as narwhals declares it with a private descriptor, which pyright does not match against `nw.Implementation`.
    @property
    def implementation(self) -> Any: ...

    def filter(self, predicate: nw.Series[Any], /) -> Self: ...

    def to_native(self) -> IntoArray: ...


@runtime_checkable
class PytzTimezone(Protocol):
    """A `pytz` timezone, as used by pandas 2. Setting it as `tzinfo` directly gives the wrong UTC offset."""

    def localize(self, dt: datetime, /) -> datetime: ...
