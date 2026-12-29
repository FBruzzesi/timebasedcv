---
icon: lucide/scale
---

# Compare rolling and expanding windows

```python exec="yes" session="windows"
--8<-- "docs/snippets/show.py"
```

In this tutorial, you use cross validation to answer a question: must a model use all the past data, or only the recent
data? You compare the two alternatives on data that changes during the year.

Before you start, do the tutorial [Your first time-based cross validation](first-cross-validation.md).

## Make the data

Three shops sell the same product. Make the number of orders for each shop and each day of 2023:

```python exec="yes" source="above" session="windows"
--8<-- "docs/snippets/orders.py:3:"
```

Plot the price and the orders, before and after the change in July:

```python exec="yes" source="above" session="windows"
import matplotlib.pyplot as plt

is_before = time < np.datetime64("2023-07-01")

fig, ax = plt.subplots()
ax.scatter(price[is_before], orders[is_before], s=8, label="January to June")
ax.scatter(price[~is_before], orders[~is_before], s=8, marker="^", label="July to December")
ax.set(title="Orders and price", xlabel="Price", ylabel="Orders")
ax.legend()
```

```python exec="yes" html="yes" session="windows"
show(fig, alt="Scatter plot of orders and price. From July, the orders decrease faster when the price increases.")
```

The relation between price and orders changes in July. A model that learned the first relation makes incorrect forecasts
for the second one.

## Make two splitters

Make one splitter for each alternative. The two splitters forecast one month at a time:

* [`RollingTimeSplit`][timebasedcv.core.RollingTimeSplit] trains on the last 2 months only.
* [`ExpandingTimeSplit`][timebasedcv.core.ExpandingTimeSplit] trains on all the past months, and on 2 months or more.

```python exec="yes" source="above" session="windows"
from timebasedcv import ExpandingTimeSplit, RollingTimeSplit

splitters = {
    "rolling": RollingTimeSplit(frequency="months", train_size=2, forecast_horizon=1),
    "expanding": ExpandingTimeSplit(frequency="months", train_size=2, forecast_horizon=1),
}
```

Plot the splits of the two splitters:

??? example "Code of `plot_splits`"

    ```python exec="yes" source="above" session="windows"
    --8<-- "docs/snippets/plot_splits.py"
    ```

```python exec="yes" source="above" session="windows"
fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
for ax, (name, splitter) in zip(axes, splitters.items()):
    plot_splits(ax, splitter.split(time, time_series=time), title=f"{name} window")
```

```python exec="yes" html="yes" session="windows"
show(fig, alt="Two plots with ten splits each. The rolling train sets have a length of two months. The expanding train sets all start in January and become longer.")
```

The forecast sets are the same in the two plots. Only the train sets are different. Thus, you can compare the errors of
the two splitters month by month.

## Calculate the error of each month

Put the data in the types of your library:

=== "pandas"

    ```python exec="yes" source="above" session="windows"
    import pandas as pd

    df = pd.DataFrame({"time": time, "price": price, "orders": orders})
    X, target, time_series = df[["price"]], df["orders"], df["time"]
    ```

=== "Polars"

    ```python exec="yes" source="above" session="windows"
    import polars as pl

    df = pl.DataFrame({"time": time, "price": price, "orders": orders})
    X, target, time_series = df.select("price"), df["orders"], df["time"]
    ```

=== "PyArrow"

    ```python exec="yes" source="above" session="windows"
    import pyarrow as pa

    table = pa.table({"time": time, "price": price, "orders": orders})
    X, target, time_series = table.select(["price"]), table["orders"], table["time"]
    ```

=== "NumPy"

    ```python exec="yes" source="above" session="windows"
    X, target, time_series = np.column_stack([price]), orders, time
    ```

=== "Dask"

    ```python exec="yes" source="above" session="windows"
    import dask.array as da

    X = da.from_array(np.column_stack([price]), chunks=500)
    target = da.from_array(orders, chunks=500)
    time_series = da.from_array(time, chunks=500)
    ```

Set `return_splitstate=True` to get the dates of each split as a [`SplitState`][timebasedcv.splitstate.SplitState]. Then
train a model on each split, and keep the error with the month of the forecast:

```python exec="yes" source="above" session="windows"
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

errors = {}
for name, splitter in splitters.items():
    errors[name] = {}
    for data, state in splitter.split(X, target, time_series=time_series, return_splitstate=True):
        X_train, X_forecast, y_train, y_forecast = data
        forecast = LinearRegression().fit(X_train, y_train).predict(X_forecast)
        errors[name][state.forecast_start] = mean_absolute_error(y_forecast, forecast)
```

Plot the errors:

```python exec="yes" source="above" session="windows"
fig, ax = plt.subplots()
for (name, error), style in zip(errors.items(), ["o-", "s--"]):
    ax.plot(list(error.keys()), list(error.values()), style, label=f"{name} window")

ax.set(title="Error of each month", ylabel="Mean absolute error", ylim=(0, None))
ax.legend()
```

```python exec="yes" html="yes" session="windows"
show(fig, alt="Line plot of the mean absolute error of each month. The two lines are equal until June and increase in July. The rolling line is low again from September, but the expanding line stays high.")
```

## Read the result

* **Until June**, the two windows have almost the same error. The relation does not change, so old data is still
    correct.
* **In July**, the two errors increase. No model can learn a change before it occurs.
* **From September**, the error of the rolling window is low again, because its 2 months contain only new data. The
    expanding window still uses the old relation, and its error decreases slowly.

For this data, the rolling window is better. If the relation never changes, more data usually helps, and the expanding
window can be better. Make this comparison with your data before you select a window.

## Next steps

* To select the parameters of a model, do the tutorial [Tune and test a forecast model](tune-and-test.md).
* To understand the two windows, read [How splits are made](../explanation/how-splits-are-made.md#window).
