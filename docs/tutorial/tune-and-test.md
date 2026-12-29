---
icon: lucide/flask-conical
---

# Tune and test a forecast model

```python exec="yes" session="energy"
--8<-- "docs/snippets/show.py"
```

In this tutorial, you select the best parameter of a model with cross validation. Then you test the model on data that
it never used. You use [`ExpandingTimeSplit`][timebasedcv.core.ExpandingTimeSplit] and
[`TimeBasedCVSplitter`][timebasedcv.sklearn.TimeBasedCVSplitter].

Before you start, do the tutorial [Your first time-based cross validation](first-cross-validation.md).

## Make the data

Make 1500 measurements of energy demand, at irregular times during 90 days:

```python exec="yes" source="above" session="energy"
--8<-- "docs/snippets/energy.py:3:"
```

Plot the demand for each hour of the day:

```python exec="yes" source="above" session="energy"
import matplotlib.pyplot as plt

fig, ax = plt.subplots()
ax.scatter(hour, demand, s=6)
ax.set(title="Energy demand", xlabel="Hour of the day", ylabel="Demand")
```

```python exec="yes" html="yes" session="energy"
show(fig, alt="Scatter plot of energy demand by hour of the day. The demand is high in the early morning and in the evening, and low at midday.")
```

The relation is not a straight line. Thus, use a decision tree. Its `max_depth` parameter controls how much detail the
tree learns, and you must find a good value for it.

Put the data in the types of your library:

=== "pandas"

    ```python exec="yes" source="above" session="energy"
    import pandas as pd

    df = pd.DataFrame({"time": time, "hour": hour, "temperature": temperature, "demand": demand})
    X, target, time_series = df[["hour", "temperature"]], df["demand"], df["time"]
    ```

=== "Polars"

    ```python exec="yes" source="above" session="energy"
    import polars as pl

    df = pl.DataFrame({"time": time, "hour": hour, "temperature": temperature, "demand": demand})
    X, target, time_series = df.select("hour", "temperature"), df["demand"], df["time"]
    ```

=== "PyArrow"

    ```python exec="yes" source="above" session="energy"
    import pyarrow as pa

    table = pa.table({"time": time, "hour": hour, "temperature": temperature, "demand": demand})
    X, target, time_series = table.select(["hour", "temperature"]), table["demand"], table["time"]
    ```

=== "NumPy"

    ```python exec="yes" source="above" session="energy"
    X, target, time_series = np.column_stack([hour, temperature]), demand, time
    ```

=== "Dask"

    ```python exec="yes" source="above" session="energy"
    import dask.array as da

    X = da.from_array(np.column_stack([hour, temperature]), chunks=500)
    target = da.from_array(demand, chunks=500)
    time_series = da.from_array(time, chunks=500)
    ```

## Keep the last two weeks for the final test

The cross validation must not use the data of the final test. Make one split from the end of the period, with
[`mode`](../api/parameters.md#mode) set to `"backward"`:

```python exec="yes" source="above" result="text" session="energy"
from timebasedcv import ExpandingTimeSplit

holdout = ExpandingTimeSplit(frequency="days", train_size=60, forecast_horizon=14, mode="backward")
splits = holdout.split(X, target, time_series, time_series=time_series)

X_past, X_test, y_past, y_test, time_past, time_test = next(splits)

print(f"Past: {len(time_past)} samples, test: {len(time_test)} samples")
```

The first split of the backward mode contains the latest data. With
[`ExpandingTimeSplit`][timebasedcv.core.ExpandingTimeSplit], all the earlier data goes in the other part.

## Make the splits for the search

scikit-learn needs a [`TimeBasedCVSplitter`][timebasedcv.sklearn.TimeBasedCVSplitter]. Give it the time series of the
past data:

```python exec="yes" source="above" session="energy"
from timebasedcv.sklearn import TimeBasedCVSplitter

cv = TimeBasedCVSplitter(
    frequency="days",
    train_size=28,
    forecast_horizon=14,
    time_series=time_past,
)
```

This class returns indices, and not data. Use the indices to plot the splits, and add the test period:

??? example "Code of `plot_splits`"

    ```python exec="yes" source="above" session="energy"
    --8<-- "docs/snippets/plot_splits.py"
    ```

```python exec="yes" source="above" session="energy"
past = np.asarray(time_past)
test = np.asarray(time_test)

splits = ((past[train], past[forecast]) for train, forecast in cv.split())

fig, ax = plt.subplots()
plot_splits(ax, splits, title="Splits of the search")
ax.axvspan(test.min(), test.max(), facecolor="white", edgecolor="black", linestyle="--")
ax.text(test.min(), 1, " Final test")
```

```python exec="yes" html="yes" session="energy"
show(fig, alt="Four splits of the search, in one row each. A white area with a dashed border shows the period of the final test. No split uses it.")
```

## Find the best parameter

Give the splitter to `GridSearchCV`, and try some values of `max_depth`:

```python exec="yes" source="above" result="text" session="energy"
from sklearn.model_selection import GridSearchCV
from sklearn.tree import DecisionTreeRegressor

depths = [1, 2, 3, 4, 5, 6, 8, 10, 12]
search = GridSearchCV(
    estimator=DecisionTreeRegressor(random_state=42),
    param_grid={"max_depth": depths},
    scoring="neg_mean_absolute_error",
    cv=cv,
).fit(X_past, y_past)

print(f"Best max_depth: {search.best_params_['max_depth']}")
```

Plot the mean error for each value:

```python exec="yes" source="above" session="energy"
errors = -search.cv_results_["mean_test_score"]

fig, ax = plt.subplots()
ax.plot(depths, errors, marker="o")
ax.axvline(search.best_params_["max_depth"], color="black", linestyle="--", label="Best value")
ax.set(title="Error of each depth", xlabel="max_depth", ylabel="Mean absolute error")
ax.legend()
```

```python exec="yes" html="yes" session="energy"
show(fig, alt="Line plot of the mean absolute error for each depth. The error decreases, has a minimum at the best value, and then increases.")
```

A tree that is too small does not learn the peaks. A tree that is too large learns the noise.

## Test the model

After the search, scikit-learn trains the best model on all the past data. Compare its forecast with the final test:

```python exec="yes" source="above" result="text" session="energy"
from sklearn.metrics import mean_absolute_error

forecast = search.predict(X_test)
print(f"Error of the search: {-search.best_score_:.2f}")
print(f"Error of the test: {mean_absolute_error(y_test, forecast):.2f}")

fig, ax = plt.subplots()
ax.plot(test, np.asarray(y_test), "o", markersize=3, label="Demand")
ax.plot(test, forecast, linewidth=1, label="Forecast")
ax.set(title="Final test", ylabel="Demand")
ax.tick_params(axis="x", rotation=30)
ax.legend()
```

```python exec="yes" html="yes" session="energy"
show(fig, alt="Line plot of the forecast on top of the measured demand in the two weeks of the final test. The forecast follows the daily peaks.")
```

The two errors are similar. Thus, the cross validation gave a good estimate of the error on new data.

## Next steps

* To use different search classes, read [Tune a scikit-learn model](../how-to/scikit-learn.md).
* To understand why there are two classes, read
    [Differences from scikit-learn](../explanation/scikit-learn-differences.md).
