from __future__ import annotations

from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Literal, TypeAlias, TypedDict, TypeVar

import dask.array as da
import numpy as np
import pytest

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from numpy.typing import NDArray

    from timebasedcv._typing import FrequencyUnit, IntoArray, ModeType, WindowType

RNG = np.random.default_rng(seed=42)

GeneratedTestData: TypeAlias = (
    "tuple[datetime, datetime, NDArray[np.datetime64], NDArray[np.float64], NDArray[np.float64]]"
)
"""Return type of the `generate_test_data` fixture: `(start_dt, end_dt, time_series, X, y)`."""

Backend: TypeAlias = Literal["pandas", "polars", "pyarrow"]
"""The eager dataframe backends the test suite builds."""

ArrayConstructor: TypeAlias = "Callable[[NDArray[np.generic]], IntoArray]"
"""Builds a splittable array from a numpy array."""


class _RequiredCvKwargs(TypedDict):
    """The constructor arguments every time-based split requires."""

    frequency: FrequencyUnit
    train_size: int
    forecast_horizon: int


class CvKwargs(_RequiredCvKwargs, total=False):
    """Constructor arguments for `_CoreTimeBasedSplit` and its subclasses.

    Split across two classes rather than using `NotRequired`, which reports the wrong `__required_keys__` at runtime on
    Python 3.10 under `from __future__ import annotations`.
    """

    gap: int
    stride: int | None
    window: WindowType
    mode: ModeType


# Declared so that `dask.array.from_array`, which carries no annotations, does not leak an unknown type into the
# fixture. `dask` ships `py.typed` but leaves this function unannotated, hence the suppression.
_ARRAY_CONSTRUCTORS: list[ArrayConstructor] = [
    np.asarray,
    da.from_array,  # pyright: ignore[reportUnknownMemberType]
]
_BACKENDS: tuple[Backend, ...] = ("pandas", "polars", "pyarrow")


@pytest.fixture
def sample_list() -> list[int]:
    """Returns a sample list."""
    return [1, 2, 3, 4, 5]


@pytest.fixture
def sample_pairs() -> list[tuple[int, int]]:
    """Returns a sample list of pairs."""
    return [(1, 2), (2, 3), (3, 4), (4, 5)]


@pytest.fixture
def base_kwargs() -> CvKwargs:
    """Base set of values in the configuration."""
    return {
        "frequency": "days",
        "train_size": 10,
        "forecast_horizon": 5,
        "gap": 2,
        "stride": 1,
        "window": "rolling",
        "mode": "forward",
    }


_T = TypeVar("_T")


def _param(request: pytest.FixtureRequest, values: Sequence[_T]) -> _T:
    """Returns the parametrized value for `request`, typed as an element of `values`.

    `pytest.FixtureRequest.param` is `Any`, so a fixture body has to recover the element type somewhere. Looking the
    value back up in the same sequence that was handed to `@pytest.fixture(params=...)` beats a `cast` per fixture on
    two counts: the parameter list and the return annotation cannot drift apart, since one is derived from the other,
    and the lookup actually checks at runtime that the value came from that list.
    """
    return values[values.index(request.param)]


_TRAIN_SIZES = (3, 6)
_FORECAST_HORIZONS = (3, 4)
_GAPS = (1, 2)
_STRIDES: tuple[int | None, ...] = (None, 3)
_WINDOWS: tuple[WindowType, ...] = ("rolling", "expanding")
_MODES: tuple[ModeType, ...] = ("forward", "backward")


@pytest.fixture(params=_TRAIN_SIZES)
def train_size(request: pytest.FixtureRequest) -> int:
    """Fixture for setting the train_size parameter."""
    return _param(request, _TRAIN_SIZES)


@pytest.fixture(params=_FORECAST_HORIZONS)
def forecast_horizon(request: pytest.FixtureRequest) -> int:
    """Fixture for setting the forecast_horizon parameter."""
    return _param(request, _FORECAST_HORIZONS)


@pytest.fixture(params=_GAPS)
def gap(request: pytest.FixtureRequest) -> int:
    """Fixture for setting the gap parameter."""
    return _param(request, _GAPS)


@pytest.fixture(params=_STRIDES)
def stride(request: pytest.FixtureRequest) -> int | None:
    """Fixture for setting the stride parameter."""
    return _param(request, _STRIDES)


@pytest.fixture(params=_WINDOWS)
def window(request: pytest.FixtureRequest) -> WindowType:
    """Fixture that provides a parameterized window type for testing."""
    return _param(request, _WINDOWS)


@pytest.fixture(params=_MODES)
def mode(request: pytest.FixtureRequest) -> ModeType:
    """Fixture for setting the mode parameter."""
    return _param(request, _MODES)


@pytest.fixture
def valid_kwargs(
    train_size: int,
    forecast_horizon: int,
    gap: int,
    stride: int | None,
    window: WindowType,
    mode: ModeType,
) -> CvKwargs:
    """Valid combination of settings."""
    return {
        "frequency": "days",
        "train_size": train_size,
        "forecast_horizon": forecast_horizon,
        "gap": gap,
        "stride": stride,
        "window": window,
        "mode": mode,
    }


@pytest.fixture(scope="session")
def generate_test_data() -> GeneratedTestData:
    """Generate start and end time, time series, X, and y for testing purposes.

    Returns:
        tuple: A tuple containing the start datetime, end datetime, time series, X and y.
    """
    start_dt, end_dt = datetime(2023, 1, 1), datetime(2023, 1, 31)
    time_series: NDArray[np.datetime64] = np.arange(start_dt, end_dt, timedelta(hours=1))
    size = len(time_series)

    X = RNG.normal(size=(size, 2))
    y = X[:, 0] + X[:, 1] + RNG.normal(size=size) / 100
    return start_dt, end_dt, time_series, X, y


@pytest.fixture(params=_BACKENDS)
def backend(request: pytest.FixtureRequest) -> Backend:
    """Fixture to return the name of an eager dataframe backend."""
    return _param(request, _BACKENDS)


@pytest.fixture(params=_ARRAY_CONSTRUCTORS)
def array_constructor(request: pytest.FixtureRequest) -> ArrayConstructor:
    """Fixture to return an array constructor."""
    return _param(request, _ARRAY_CONSTRUCTORS)
