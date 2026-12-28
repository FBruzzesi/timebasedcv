# Tune a scikit-learn model

To use time-based splits in scikit-learn, use `TimeBasedCVSplitter`. You can give it to all the scikit-learn functions
and classes that have a `cv` parameter.

1. Make the data:

    ```python exec="yes" source="above" session="sklearn"
    --8<-- "docs/snippets/data.py"
    ```

2. Put the data in the types of your library:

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

        X = da.from_array(np.column_stack([a, b]), chunks=100)
        target = da.from_array(y, chunks=100)
        time_series = da.from_array(time, chunks=100)
        ```

3. Make the splitter. Give the time series to the splitter, and not to `fit`:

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

4. Give the splitter to the search, and start the search:

    ```python exec="yes" source="above" result="text" session="sklearn"
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import RandomizedSearchCV

    search = RandomizedSearchCV(
        estimator=Ridge(),
        param_distributions={
            "alpha": np.linspace(0.1, 2, 10),
            "fit_intercept": [True, False],
        },
        cv=cv,
        random_state=42,
    ).fit(X, target)

    print(f"Number of splits: {search.n_splits_}")
    print(f"Best alpha: {search.best_params_['alpha']:.2f}")
    ```

scikit-learn uses the indices from the splitter to select the rows of `X` and `y`. Thus, `X` and `y` must have a type that
your version of scikit-learn can use.

If some scores are `nan`, refer to [Remove empty splits](empty-splits.md).
