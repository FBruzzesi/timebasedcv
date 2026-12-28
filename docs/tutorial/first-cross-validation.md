# Your first time-based cross validation

In this tutorial, you split a small dataset by time. Then you plot the splits, and you calculate the score of a model on
each split. You must know the basics of cross validation.

The examples show pandas, Polars, PyArrow, NumPy and Dask. Select the tab of your library. The website then shows that
library in all the examples.

## Install the libraries

```bash
python -m pip install "timebasedcv[scikit-learn]" numpy plotly
```

Install the library of your data also: `pandas`, `polars`, `pyarrow` or `"dask[array]"`.

## Make the data

Make a dataset with 400 samples in January 2023. The number of samples is different for each day.

```python exec="yes" source="above" session="tutorial" title="Make the data"
--8<-- "docs/snippets/data.py"
```

Count the samples of the first days:

```python exec="yes" source="above" result="text" session="tutorial"
days, counts = np.unique(time.astype("datetime64[D]"), return_counts=True)

for day, count in zip(days[:5], counts[:5]):
    print(f"{day}: {count} samples")
```

## Make a splitter

Make a `TimeBasedSplit` object. This splitter uses 10 days to train and 5 days to forecast. It ignores 1 day between the
two sets, and it moves 3 days forward after each split.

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

## Split the data

Put the data in the types of your library. Then call `split` with the data, and with the time of each sample:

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

    X = da.from_array(np.column_stack([a, b]), chunks=100)
    target = da.from_array(y, chunks=100)
    time_series = da.from_array(time, chunks=100)

    for X_train, X_forecast, y_train, y_forecast in splitter.split(X, target, time_series=time_series):
        print(f"{type(X_train).__name__}: train {X_train.shape}, forecast {X_forecast.shape}")
    ```

    `split` loads the time series in memory. The arrays that it returns stay lazy.

For each input, `split` returns a train part and a forecast part, in the type of the input. The number of rows changes, because each split has a
constant number of days and not a constant number of samples.

The splits are the same for all the libraries, because they use only the time series.

The last forecast set is small. The data stops before the end of its 5 days.

## Plot the splits

Look at the splits. This function draws one row for each split:

??? example "Code of `plot_splits`"

    ```python exec="yes" source="above" session="tutorial"
    --8<-- "docs/snippets/plot_splits.py"
    ```

```python exec="yes" source="above" session="tutorial"
splits = splitter.split(time, y, time_series=time)
fig = plot_splits(splits, title="Time-based cross validation")
```

```python exec="yes" html="yes" session="tutorial"
print(fig.to_html(full_html=False, include_plotlyjs="cdn", div_id="tutorial-splits"))
```

In each row, the forecast set is later than the train set. The empty space between them is the gap.

## Calculate the score of a model

Train a model on each train set, and calculate its score on the related forecast set:

```python exec="yes" source="above" result="text" session="tutorial"
from sklearn.linear_model import Ridge

for X_train, X_forecast, y_train, y_forecast in splitter.split(X, target, time_series=time_series):
    model = Ridge().fit(X_train, y_train)
    print(f"R2 score: {model.score(X_forecast, y_forecast):.2f}")
```

You completed a time-based cross validation. The model never used data from the future.

## Next steps

* To change the shape of the splits, read [How splits are made](../explanation/how-splits-are-made.md).
* To find the best parameters of a model, read [Tune a scikit-learn model](../how-to/scikit-learn.md).
* To use dataframes and arrays together, read
    [Supported inputs and dependencies](../api/supported-inputs.md#permitted-combinations).
