---
icon: lucide/rocket
---

# Your first time-based cross validation

```python exec="yes" session="tutorial"
--8<-- "docs/snippets/show.py"
```

In this tutorial, you split a small dataset by time. Then you plot the splits, and you calculate the score of a model on
each split. You must know the basics of cross validation.

The examples show pandas, Polars, PyArrow, NumPy and Dask. Select the tab of your library. The website then shows that
library in all the examples.

## Install the libraries

```bash
python -m pip install "timebasedcv[scikit-learn]" numpy matplotlib
```

Install the library of your data also: `pandas`, `polars`, `pyarrow` or `"dask[array]"`.

## Make the data

Make a dataset with 400 samples in January 2023:

```python exec="yes" source="above" session="tutorial"
--8<-- "docs/snippets/data.py:3:"
```

Plot the number of samples for each day:

```python exec="yes" source="above" session="tutorial"
import matplotlib.pyplot as plt

days, counts = np.unique(time.astype("datetime64[D]"), return_counts=True)

fig, ax = plt.subplots()
ax.bar(days, counts)
ax.set(title="Samples for each day", ylabel="Number of samples")
```

```python exec="yes" html="yes" session="tutorial"
show(fig, alt="Bar plot of the number of samples for each day of January 2023. The bars have different heights.")
```

The number of samples is different for each day. Thus, a splitter that counts samples cannot make splits with a constant
number of days.

## Make a splitter

Make a [`TimeBasedSplit`][timebasedcv.core.TimeBasedSplit] object. This splitter uses 10 days to train and 5 days to
forecast. It ignores 1 day between the two sets, and it moves 3 days forward after each split.

```python exec="yes" source="above" session="tutorial"
from timebasedcv import TimeBasedSplit

splitter = TimeBasedSplit(
    frequency="days",
    train_size=10,
    forecast_horizon=5,
    gap=1,
    stride=3,
)
```

For a description of each parameter, refer to [Parameters](../api/parameters.md).

## Split the data

Put the data in the types of your library. Then call [`split`][timebasedcv.core.TimeBasedSplit.split] with the data, and
with the time of each sample:

=== "pandas"

    ```python exec="yes" source="above" result="text" session="tutorial"
    import pandas as pd

    df = pd.DataFrame({"time": time, "a": a, "b": b, "y": y})
    X, target, time_series = df[["a", "b"]], df["y"], df["time"]

    for X_train, X_forecast, y_train, y_forecast in splitter.split(X, target, time_series=time_series):
        print(f"{type(X_train).__name__}: train {X_train.shape}, forecast {X_forecast.shape}")
    ```

=== "Polars"

    ```python exec="yes" source="above" result="text" session="tutorial"
    import polars as pl

    df = pl.DataFrame({"time": time, "a": a, "b": b, "y": y})
    X, target, time_series = df.select("a", "b"), df["y"], df["time"]

    for X_train, X_forecast, y_train, y_forecast in splitter.split(X, target, time_series=time_series):
        print(f"{type(X_train).__name__}: train {X_train.shape}, forecast {X_forecast.shape}")
    ```

=== "PyArrow"

    ```python exec="yes" source="above" result="text" session="tutorial"
    import pyarrow as pa

    table = pa.table({"time": time, "a": a, "b": b, "y": y})
    X, target, time_series = table.select(["a", "b"]), table["y"], table["time"]

    for X_train, X_forecast, y_train, y_forecast in splitter.split(X, target, time_series=time_series):
        print(f"{type(X_train).__name__}: train {X_train.shape}, forecast {X_forecast.shape}")
    ```

=== "NumPy"

    ```python exec="yes" source="above" result="text" session="tutorial"
    X, target, time_series = np.column_stack([a, b]), y, time

    for X_train, X_forecast, y_train, y_forecast in splitter.split(X, target, time_series=time_series):
        print(f"{type(X_train).__name__}: train {X_train.shape}, forecast {X_forecast.shape}")
    ```

=== "Dask"

    ```python exec="yes" source="above" result="text" session="tutorial"
    import dask.array as da

    X = da.from_array(np.column_stack([a, b]), chunks=500)
    target = da.from_array(y, chunks=500)
    time_series = da.from_array(time, chunks=500)

    for X_train, X_forecast, y_train, y_forecast in splitter.split(X, target, time_series=time_series):
        print(f"{type(X_train).__name__}: train {X_train.shape}, forecast {X_forecast.shape}")
    ```

    [`split`][timebasedcv.core.TimeBasedSplit.split] loads the time series in memory. The arrays that it returns stay
    lazy.

For each input, [`split`][timebasedcv.core.TimeBasedSplit.split] returns a train part and a forecast part, in the type
of the input. The splits are the same for all the libraries, because they use only the time series.

## Plot the splits

The function `plot_splits` draws one row for each split, and one line for each sample. Copy its code:

??? example "Code of `plot_splits`"

    ```python exec="yes" source="above" session="tutorial"
    --8<-- "docs/snippets/plot_splits.py"
    ```

Split the time series itself, and plot the result:

```python exec="yes" source="above" session="tutorial"
fig, ax = plt.subplots()
plot_splits(ax, splitter.split(time, time_series=time), title="Time-based splits")
```

```python exec="yes" html="yes" session="tutorial"
show(fig, alt="Seven rows, one for each split. In each row, the forecast samples are later than the train samples, with a gap of one day between them.")
```

Look at the plot:

* In each row, the forecast set is later than the train set. The empty space between them is the
    [`gap`](../api/parameters.md#gap).
* Each row starts 3 days after the previous row. This is the [`stride`](../api/parameters.md#stride).
* The last forecast set is short, because the data stops before the end of its 5 days.

## Calculate the score of a model

Train a model on each train set, and calculate its score on the related forecast set:

```python exec="yes" source="above" session="tutorial"
from sklearn.linear_model import Ridge

scores = []
for X_train, X_forecast, y_train, y_forecast in splitter.split(X, target, time_series=time_series):
    model = Ridge().fit(X_train, y_train)
    scores.append(model.score(X_forecast, y_forecast))

fig, ax = plt.subplots()
ax.bar(range(1, len(scores) + 1), scores)
ax.axhline(np.mean(scores), color="black", linestyle="--", label=f"Mean: {np.mean(scores):.2f}")
ax.set(title="Score of each split", xlabel="Split", ylabel="R2 score")
ax.legend(loc="lower right")
```

```python exec="yes" html="yes" session="tutorial"
show(fig, alt="Bar plot of the R2 score of each split, with a dashed line for the mean score.")
```

You completed a time-based cross validation. The model never used data from the future.

## Next steps

* To learn when old data helps a model, do the tutorial
    [Compare rolling and expanding windows](compare-windows.md).
* To learn how to select the parameters of a model, do the tutorial
    [Tune and test a forecast model](tune-and-test.md).
* To understand the shape of the splits, read [How splits are made](../explanation/how-splits-are-made.md).
