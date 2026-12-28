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
    """The arguments that all the time-based splitters need."""

    frequency: FrequencyUnit
    train_size: int
    forecast_horizon: int


class CvKwargs(_RequiredCvKwargs, total=False):
    """Constructor arguments for `_CoreTimeBasedSplit` and its subclasses.

    There are two classes because `NotRequired` is not reliable here. In Python 3.10, with
    `from __future__ import annotations`, it gives an incorrect `__required_keys__` at runtime.
    """

    gap: int
    stride: int | None
    window: WindowType
    mode: ModeType


# `dask` has a `py.typed` file, but `dask.array.from_array` has no annotations. The annotation here prevents an unknown
# type in the fixture.
_ARRAY_CONSTRUCTORS: list[ArrayConstructor] = [
    np.asarray,
    da.from_array,  # pyright: ignore[reportUnknownMemberType]
]
_BACKENDS: tuple[Backend, ...] = ("pandas", "polars", "pyarrow")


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
    """Return the parameter of `request`, with the type of the elements of `values`.

    `pytest.FixtureRequest.param` is `Any`, so each fixture must find the type again. This function looks for the value
    in the sequence that `@pytest.fixture(params=...)` uses. This is better than a `cast`, because the list and the type
    always agree. It also checks at runtime that the value is in the list.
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
    """Return a value of `train_size`."""
    return _param(request, _TRAIN_SIZES)


@pytest.fixture(params=_FORECAST_HORIZONS)
def forecast_horizon(request: pytest.FixtureRequest) -> int:
    """Return a value of `forecast_horizon`."""
    return _param(request, _FORECAST_HORIZONS)


@pytest.fixture(params=_GAPS)
def gap(request: pytest.FixtureRequest) -> int:
    """Return a value of `gap`."""
    return _param(request, _GAPS)


@pytest.fixture(params=_STRIDES)
def stride(request: pytest.FixtureRequest) -> int | None:
    """Return a value of `stride`."""
    return _param(request, _STRIDES)


@pytest.fixture(params=_WINDOWS)
def window(request: pytest.FixtureRequest) -> WindowType:
    """Return a value of `window`."""
    return _param(request, _WINDOWS)


@pytest.fixture(params=_MODES)
def mode(request: pytest.FixtureRequest) -> ModeType:
    """Return a value of `mode`."""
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
    """Return a valid combination of parameters."""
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
    """Make the bounds, the time series, `X` and `y` for the tests.

    Returns:
        The start, the end, the time series, `X` and `y`.
    """
    start_dt, end_dt = datetime(2023, 1, 1), datetime(2023, 1, 31)
    time_series: NDArray[np.datetime64] = np.arange(start_dt, end_dt, timedelta(hours=1))
    size = len(time_series)

    X = RNG.normal(size=(size, 2))
    y = X[:, 0] + X[:, 1] + RNG.normal(size=size) / 100
    return start_dt, end_dt, time_series, X, y


@pytest.fixture(params=_BACKENDS)
def backend(request: pytest.FixtureRequest) -> Backend:
    """Return the name of a dataframe library."""
    return _param(request, _BACKENDS)


@pytest.fixture(params=_ARRAY_CONSTRUCTORS)
def array_constructor(request: pytest.FixtureRequest) -> ArrayConstructor:
    """Return a function that makes an array."""
    return _param(request, _ARRAY_CONSTRUCTORS)
