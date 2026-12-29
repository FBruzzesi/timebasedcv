---
icon: lucide/sliders-horizontal
---

# Tune a scikit-learn model

```python exec="yes" session="sklearn"
--8<-- "docs/snippets/show.py"
```

To use time-based splits in scikit-learn, use [`TimeBasedCVSplitter`][timebasedcv.sklearn.TimeBasedCVSplitter]. You can
give it to all the scikit-learn functions and classes that have a `cv` parameter.

## Prepare the data

Make the data:

```python exec="yes" source="above" session="sklearn"
--8<-- "docs/snippets/data.py:3:"
```

Put the data in the types of your library:

=== "pandas"

    ```python exec="yes" source="above" session="sklearn"
    import pandas as pd

    df = pd.DataFrame({"time": time, "a": a, "b": b, "y": y})
    X, target, time_series = df[["a", "b"]], df["y"], df["time"]
    ```

=== "Polars"

    ```python exec="yes" source="above" session="sklearn"
    import polars as pl

    df = pl.DataFrame({"time": time, "a": a, "b": b, "y": y})
    X, target, time_series = df.select("a", "b"), df["y"], df["time"]
    ```

=== "PyArrow"

    ```python exec="yes" source="above" session="sklearn"
    import pyarrow as pa

    table = pa.table({"time": time, "a": a, "b": b, "y": y})
    X, target, time_series = table.select(["a", "b"]), table["y"], table["time"]
    ```

=== "NumPy"

    ```python exec="yes" source="above" session="sklearn"
    X, target, time_series = np.column_stack([a, b]), y, time
    ```

=== "Dask"

    ```python exec="yes" source="above" session="sklearn"
    import dask.array as da

    X = da.from_array(np.column_stack([a, b]), chunks=500)
    target = da.from_array(y, chunks=500)
    time_series = da.from_array(time, chunks=500)
    ```

scikit-learn uses the indices from the splitter to select the rows of `X` and `y`. Thus, `X` and `y` must have a type
that your version of scikit-learn can use.

## Make the splitter

Give the time series to the splitter, and not to `fit`:

```python exec="yes" source="above" session="sklearn"
from timebasedcv.sklearn import TimeBasedCVSplitter

cv = TimeBasedCVSplitter(
    frequency="days",
    train_size=10,
    forecast_horizon=3,
    stride=2,
    time_series=time_series,
)
```

## Start the search

Give the splitter to the search as `cv`:

```python exec="yes" source="above" result="text" session="sklearn"
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV

alphas = np.logspace(-1, 3, 9)
search = GridSearchCV(estimator=Ridge(), param_grid={"alpha": alphas}, cv=cv).fit(X, target)

print(f"Number of splits: {search.n_splits_}")
print(f"Best alpha: {search.best_params_['alpha']:.2f}")
```

## Plot the scores

The search keeps the score of each split. Plot them to see if one split controls the result:

```python exec="yes" source="above" session="sklearn"
import matplotlib.pyplot as plt

fig, ax = plt.subplots()
for number in range(search.n_splits_):
    ax.semilogx(alphas, search.cv_results_[f"split{number}_test_score"], color="tab:gray", linewidth=0.8)

ax.semilogx(alphas, search.cv_results_["mean_test_score"], color="C0", marker="o", label="Mean")
ax.set(title="Score of each split", xlabel="alpha", ylabel="R2 score")
ax.legend()
```

```python exec="yes" html="yes" session="sklearn"
show(fig, alt="Line plot of the R2 score for each alpha. Thin lines show the splits and a thick line with markers shows the mean. The score decreases for large values.")
```

If some scores are `nan`, refer to [Remove empty splits](empty-splits.md).
