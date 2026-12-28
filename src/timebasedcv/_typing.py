from __future__ import annotations

from datetime import date
from typing import TYPE_CHECKING, Any, Literal, Protocol, TypeAlias, TypeVar, runtime_checkable

if TYPE_CHECKING:
    from typing_extensions import Never, Self

__all__ = (
    "BoolMask",
    "DateTimeLike",
    "FrequencyUnit",
    "HasShape",
    "IntoArray",
    "IntoTimeSeries",
    "MaskIndexable",
    "ModeType",
    "NarwhalsArray",
    "NarwhalsMask",
    "TimeComparable",
    "WindowType",
)

# `Any` appears below only as the parameter of a method the library calls with a type that implementers do not declare:
# numpy's `__getitem__` and `__ge__`, for instance, reject an arbitrary `BoolMask` and a bare `date` statically although
# both work. Return types never are `Any`, so nothing unchecked is handed back to the caller.

DateTimeLike = TypeVar("DateTimeLike", bound=date)
"""A `date`, or one of its subclasses `datetime` and `pd.Timestamp`.

Bound rather than constrained to the three types: a constraint on `pd.Timestamp` turns the whole TypeVar into `Any` for
users without `pandas` installed. Mixing the three types is rejected at runtime by `SplitState`, not statically, as
subclassing makes any mix a valid `date`.
"""

FrequencyUnit: TypeAlias = Literal[
    "days", "seconds", "microseconds", "milliseconds", "minutes", "hours", "weeks", "months", "years"
]
WindowType: TypeAlias = Literal["rolling", "expanding"]
ModeType: TypeAlias = Literal["forward", "backward"]


@runtime_checkable
class BoolMask(Protocol):
    """A boolean mask, as produced by comparing a time series against a boundary.

    Concretely one of `narwhals.Series`, a boolean `numpy.ndarray`, or a boolean `dask.array.Array`. Only the two
    operations the split loop performs on a mask are required: taking its length, and combining two of them with `&`.
    """

    def __len__(self) -> int: ...

    def __and__(self, other: Self, /) -> BoolMask: ...


@runtime_checkable
class HasShape(Protocol):
    """Anything exposing a `shape`, including objects that cannot be indexed such as `scipy.sparse.coo_matrix`."""

    @property
    def shape(self) -> tuple[int, ...]: ...


@runtime_checkable
class IntoArray(Protocol):
    """Anything accepted as an array to split: sized and indexable.

    Covers `pandas`/`polars`/`pyarrow` frames and series, `numpy` and `dask` arrays. The contract is deliberately
    minimal because everything else is narwhals' job: a supported native object is wrapped and validated by
    `narwhals.from_native`, and an unsupported one is rejected there with a clear error.

    Narwhals' own `IntoSeries` is not used for this. It declares `filter(*args: Any, **kwargs: Any)`, which pyrefly
    reads as "must accept that exact call shape" and therefore rejects for pandas, polars *and* pyarrow, whose `filter`
    methods all take named parameters. mypy and pyright treat the same declaration as a gradual signature and accept
    them. Depending on it would make the public signature reject every pyarrow input under one of the three checkers.
    """

    def __len__(self) -> int: ...

    # `object`, not `Any`: this library never looks at the result, and `object` accepts any implementer's return type
    # while still refusing to let a caller silently do arithmetic on it.
    # `Never` for the same reason: this library never indexes an `IntoArray`, so any key type satisfies the protocol.
    def __getitem__(self, key: Never, /) -> object: ...


IntoTimeSeries: TypeAlias = IntoArray
"""Anything accepted as the reference time series.

Structurally identical to [`IntoArray`][timebasedcv._typing.IntoArray]; kept as a separate name because the argument
must additionally be 1-dimensional, which is checked at runtime rather than statically. Note that `pyarrow.ChunkedArray`
has no `shape`, `min` or `max`, so a stricter static contract would exclude a supported backend.
"""


@runtime_checkable
class MaskIndexable(Protocol):
    """An array that can be sliced by a boolean mask.

    This is the fallback contract for array types that
    [narwhals](https://narwhals-dev.github.io/narwhals/){:target="_blank"} does not natively consume, such as
    `numpy.ndarray` and `dask.array.Array`. Such objects are passed through untouched and indexed with `arr[mask]`.

    Every member is typed as loosely as the implementation allows, on purpose. A protocol is only satisfiable if its
    members are true supertypes of *every* intended implementer, and third-party containers (numpy, pandas, polars,
    pyarrow, dask) carry large operator overload sets that a more specific signature fails to match.
    """

    @property
    def shape(self) -> tuple[int, ...]: ...

    def __len__(self) -> int: ...

    # `Self`, not `Any`: boolean-mask indexing preserves the container type for every supported backend. Declaring it
    # is what lets `default_indexing_method` be type-preserving without a cast.
    def __getitem__(self, mask: Any, /) -> Self: ...


@runtime_checkable
class TimeComparable(Protocol):
    """A 1-dimensional array of date-like values that can be compared against a scalar boundary.

    The fallback contract for a `time_series` narwhals does not natively consume, i.e. a `numpy` or `dask` array of
    datetimes. It needs more than [`MaskIndexable`][timebasedcv._typing.MaskIndexable] because the split boundaries
    are derived from it (`min`/`max`) and it is compared elementwise to build the train and forecast masks.
    """

    @property
    def shape(self) -> tuple[int, ...]: ...

    def __len__(self) -> int: ...

    # `object`, not `Any`: the scalar type a backend yields for its own minimum is genuinely unknown here (numpy hands
    # back `np.datetime64`, pandas a `Timestamp`), and `object` says so without disabling checking downstream. Callers
    # put the value through `timebasedcv.utils._backends.to_boundary` to get a usable date.
    def min(self) -> object: ...

    def max(self) -> object: ...

    # `BoolMask`, not `Any`: the comparison result is only ever combined with `&` and used to index.
    def __ge__(self, other: Any, /) -> BoolMask: ...

    def __lt__(self, other: Any, /) -> BoolMask: ...


@runtime_checkable
class NarwhalsArray(Protocol):
    """An array narwhals wrapped: filter it, then unwrap it.

    Stated as a protocol because `nw.DataFrame[Any].to_native()` returns `Any`, whereas this returns
    [`IntoArray`][timebasedcv._typing.IntoArray]. `to_native` is what tells it apart from native objects at runtime.
    """

    @property
    def implementation(self) -> object: ...

    def filter(self, predicate: Any, /) -> Self: ...

    def to_native(self) -> IntoArray: ...


@runtime_checkable
class NarwhalsMask(Protocol):
    """A boolean mask computed from a narwhals series, which can contain nulls."""

    def fill_null(self, value: bool) -> BoolMask: ...  # noqa: FBT001
