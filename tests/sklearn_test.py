from __future__ import annotations

from contextlib import nullcontext as does_not_raise
from typing import TYPE_CHECKING

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import RandomizedSearchCV

from timebasedcv.sklearn import TimeBasedCVSplitter

if TYPE_CHECKING:
    from contextlib import AbstractContextManager

    from tests.conftest import ArrayConstructor, CvKwargs, GeneratedTestData

RNG = np.random.default_rng(seed=42)
SIZE = 10

# A set of valid arguments


err_msg_shape = "Invalid shape: "


def test_cv_splitter(valid_kwargs: CvKwargs, generate_test_data: GeneratedTestData) -> None:
    """Tests the TimeBasedCVSplitter `__init__` and `split` methods."""
    start_dt, end_dt, time_series, X, y = generate_test_data
    cv = TimeBasedCVSplitter(
        time_series=time_series,
        start_dt=start_dt,
        end_dt=end_dt,
        **valid_kwargs,
    )

    assert cv.time_series_ is not None
    assert cv.start_dt_ is not None
    assert cv.end_dt_ is not None
    assert isinstance(cv.n_splits, int)
    assert isinstance(cv.size_, int)

    param_grid = {
        "alpha": np.linspace(0.1, 2, 10),
        "fit_intercept": [True, False],
        "positive": [True, False],
    }

    # scikit-learn has no type information, so `fit` has no types.
    random_search_cv = RandomizedSearchCV(
        estimator=Ridge(),
        param_distributions=param_grid,
        cv=cv,
        n_jobs=-1,
    ).fit(X, y)  # pyright: ignore[reportUnknownMemberType]

    assert hasattr(random_search_cv, "best_estimator_")


def test_cv_splitter_infers_bounds(
    base_kwargs: CvKwargs, array_constructor: ArrayConstructor, generate_test_data: GeneratedTestData
) -> None:
    """The splitter finds the bounds in a numpy or dask time series if you do not give them."""
    _, _, time_series, X, _ = generate_test_data
    cv = TimeBasedCVSplitter(time_series=array_constructor(time_series), **base_kwargs)

    assert len(list(cv.split(X))) == cv.get_n_splits() > 0


@pytest.mark.parametrize(
    ("x_extra", "y_extra", "g_extra", "context"),
    [
        (0, 0, 0, does_not_raise()),
        (1, 0, 0, pytest.raises(ValueError, match=err_msg_shape)),
        (0, 1, 0, pytest.raises(ValueError, match=err_msg_shape)),
        (0, 0, 1, pytest.raises(ValueError, match=err_msg_shape)),
    ],
)
def test_cv_splitter_validate_split(
    x_extra: int,
    y_extra: int,
    g_extra: int,
    context: AbstractContextManager[object],
) -> None:
    """Test the TimeBasedCVSplitter._validate_split_args static method."""
    with context:
        TimeBasedCVSplitter._validate_split_args(
            size=SIZE,
            X=RNG.normal(size=(SIZE + x_extra, 2)),
            y=RNG.normal(size=(SIZE + y_extra,)),
            groups=RNG.normal(size=(SIZE + g_extra, 2)),
        )


def test_cv_splitter_validates_shape_only_arrays() -> None:
    """The splitter checks the length of arrays with a `shape` and no index, for example `scipy.sparse.coo_matrix`."""

    class ShapeOnly:
        shape = (SIZE + 1, 2)

    with pytest.raises(ValueError, match=err_msg_shape):
        TimeBasedCVSplitter._validate_split_args(size=SIZE, X=ShapeOnly())


@pytest.mark.parametrize(
    ("array", "context"),
    [
        ([0] * SIZE, does_not_raise()),
        ([0] * (SIZE + 1), pytest.raises(ValueError, match=err_msg_shape)),
        ([0] * (SIZE - 1), pytest.raises(ValueError, match=err_msg_shape)),
        (None, does_not_raise()),
        (np.array(0), pytest.raises(ValueError, match=err_msg_shape)),
    ],
)
def test_cv_splitter_validates_length(array: object, context: AbstractContextManager[object]) -> None:
    """The splitter checks the `len()` of lists, which have no `shape`. Arrays without dimensions have no length."""
    with context:
        TimeBasedCVSplitter._validate_split_args(size=SIZE, X=array)


def test_cv_splitter_prefers_shape_over_len() -> None:
    """Scipy sparse matrices have a `shape`, but `len()` fails for them."""

    class SparseLike:
        shape = (SIZE, 2)

        def __len__(self) -> int:
            msg = "sparse matrix length is ambiguous"
            raise TypeError(msg)

    TimeBasedCVSplitter._validate_split_args(size=SIZE, X=SparseLike())


def test_cv_splitter_repr(base_kwargs: CvKwargs, generate_test_data: GeneratedTestData) -> None:
    """The repr shows the settings."""
    start_dt, _, time_series, _, _ = generate_test_data
    kwargs: CvKwargs = {**base_kwargs, "mode": "backward"}
    result = repr(TimeBasedCVSplitter(time_series=time_series, start_dt=start_dt, **kwargs))

    assert result.startswith("TimeBasedCVSplitter(")
    assert f"train_size_ = {kwargs['train_size']}" in result
    assert "mode_ = backward" in result
    assert result.endswith(f", start_dt_ = {start_dt}, end_dt_ = None)")


def test_cv_splitter_rejects_zero_dimensional_time_series(base_kwargs: CvKwargs) -> None:
    """A time series without dimensions has no length."""
    with pytest.raises(TypeError, match="unsized"):
        TimeBasedCVSplitter(time_series=np.array("2023-01-01", dtype="datetime64[D]"), **base_kwargs)
