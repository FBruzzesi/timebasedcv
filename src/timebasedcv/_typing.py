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

# Most of the `Any` parameters are here because a library declares a type that is too narrow. For example, the `__ge__`
# of numpy does not declare that it accepts a `date`.

if TYPE_CHECKING:
    # With this default, `split` returns `SplitState[date]` if there are no bounds. At runtime, it needs Python 3.13.
    DateTimeLike = TypeVarWithDefault("DateTimeLike", bound=date, default=date)
else:
    DateTimeLike = TypeVar("DateTimeLike", bound=date)
"""A `date`, or one of its subclasses `datetime` and `pd.Timestamp`.

It has a bound and not a list of the three types. With a list, it becomes `Any` for users who do not have `pandas`.
"""

FrequencyUnit: TypeAlias = Literal[
    "days", "seconds", "microseconds", "milliseconds", "minutes", "hours", "weeks", "months", "years"
]
WindowType: TypeAlias = Literal["rolling", "expanding"]
ModeType: TypeAlias = Literal["forward", "backward"]


@runtime_checkable
class BoolMask(Protocol):
    """The result of a comparison between a time series and a date."""

    def __and__(self, other: Self, /) -> BoolMask: ...


@runtime_checkable
class HasShape(Protocol):
    """An object with a `shape`. Some of these objects have no index, for example `scipy.sparse.coo_matrix`."""

    @property
    def shape(self) -> tuple[int, ...]: ...


@runtime_checkable
class IntoArray(Protocol):
    """An object that `split` accepts as data. It must have a length and an index.

    This includes `pandas`, `polars` and `pyarrow` dataframes and series, and `numpy` and `dask` arrays. The code checks
    the other conditions at runtime.

    The `IntoSeries` type of narwhals is not sufficient, because pyrefly rejects pandas, polars and pyarrow series for
    it.
    """

    def __len__(self) -> int: ...

    # With `Never`, the key can have any type.
    def __getitem__(self, key: Never, /) -> object: ...


Mask: TypeAlias = "nw.Series[Any] | NDArray[np.bool_]"
"""The rows to select. It is a narwhals series if the time series is one. If not, it is a numpy array."""

IntoTimeSeries: TypeAlias = IntoArray
"""An object that `split` accepts as time series.

It must have one dimension, and the code checks this at runtime. This type does not include `shape`, `min` and `max`,
because `pyarrow.ChunkedArray` does not have them.
"""


@runtime_checkable
class MaskIndexable(Protocol):
    """An array that accepts a boolean mask as index, for example a `numpy` or `dask` array."""

    @property
    def shape(self) -> tuple[int, ...]: ...

    def __len__(self) -> int: ...

    def __getitem__(self, mask: NDArray[np.bool_], /) -> IntoArray: ...


@runtime_checkable
class TimeComparable(Protocol):
    """An array of dates, in one dimension, that supports comparison with a date."""

    @property
    def shape(self) -> tuple[int, ...]: ...

    def __len__(self) -> int: ...

    # The type is different for each library. `timebasedcv.utils._backends.to_boundary` converts it to a date.
    def min(self) -> object: ...

    def max(self) -> object: ...

    def __ge__(self, other: Any, /) -> BoolMask: ...

    def __lt__(self, other: Any, /) -> BoolMask: ...


@runtime_checkable
class NarwhalsArray(Protocol):
    """A narwhals dataframe or series.

    This is a protocol because `nw.DataFrame[Any].to_native()` returns `Any`. Only narwhals objects have a `to_native`
    method.
    """

    # narwhals uses a private descriptor here, and pyright does not accept it as `nw.Implementation`. Thus, use `Any`.
    @property
    def implementation(self) -> Any: ...

    def filter(self, predicate: nw.Series[Any], /) -> Self: ...

    def to_native(self) -> IntoArray: ...


@runtime_checkable
class PytzTimezone(Protocol):
    """A `pytz` time zone. pandas 2 uses this type. If you set it as `tzinfo` directly, the UTC offset is incorrect."""

    def localize(self, dt: datetime, /) -> datetime: ...
