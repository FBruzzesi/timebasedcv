# Retrain a model only when necessary

Training can be slow. This guide shows how to train a model one time for each week, and not for each split. To do this,
use the dates of each split.

1. Make the data:

    ```python exec="yes" source="above" session="retrain"
    --8<-- "docs/snippets/data.py"
    ```

2. Put the data in the types of your library:

    === "pandas"

        ```python exec="yes" source="above" session="retrain"
        import pandas as pd

        df = pd.DataFrame({"time": time, "a": a, "b": b, "y": y})
        X, target, time_series = df[["a", "b"]], df["y"], df["time"]
        ```

    === "Polars"

        ```python exec="yes" source="above" session="retrain"
        import polars as pl

        df = pl.DataFrame({"time": time, "a": a, "b": b, "y": y})
        X, target, time_series = df.select("a", "b"), df["y"], df["time"]
        ```

    === "PyArrow"

        ```python exec="yes" source="above" session="retrain"
        import pyarrow as pa

        table = pa.table({"time": time, "a": a, "b": b, "y": y})
        X, target, time_series = table.select(["a", "b"]), table["y"], table["time"]
        ```

    === "NumPy"

        ```python exec="yes" source="above" session="retrain"
        X, target, time_series = np.column_stack([a, b]), y, time
        ```

    === "Dask"

        ```python exec="yes" source="above" session="retrain"
        import dask.array as da

        X = da.from_array(np.column_stack([a, b]), chunks=100)
        target = da.from_array(y, chunks=100)
        time_series = da.from_array(time, chunks=100)
        ```

3. Make the splitter:

    ```python exec="yes" source="above" session="retrain"
    from timebasedcv import TimeBasedSplit

    splitter = TimeBasedSplit(frequency="days", train_size=10, forecast_horizon=5, gap=1, stride=3)
    ```

4. Set `return_splitstate=True`. Then `split` also returns a [`SplitState`](../api/splitstate.md), which contains the
    dates of the split:

    ```python exec="yes" source="above" result="text" session="retrain"
    for _, state in splitter.split(X, target, time_series=time_series, return_splitstate=True):
        print(f"Train: {state.train_start:%d %b} to {state.train_end:%d %b}")
    ```

5. Compare the week of each split with the week of the last training. Train the model only if the week is new:

    ```python exec="yes" source="above" result="text" session="retrain"
    from sklearn.linear_model import Ridge

    model = Ridge()
    trained_week = None

    for data, state in splitter.split(X, target, time_series=time_series, return_splitstate=True):
        X_train, X_forecast, y_train, y_forecast = data

        week = state.train_start.isocalendar()[:2]
        if week != trained_week:
            model.fit(X_train, y_train)
            trained_week = week
            print(f"Train the model for week {week[1]} of {week[0]}")

        print(f"  R2 score: {model.score(X_forecast, y_forecast):.2f}")
    ```
