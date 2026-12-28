# Remove empty splits

Splits follow the calendar. If a period has no data, a train set or a forecast set can be empty. scikit-learn gives the
score `nan` to these splits.

1. Make data that has no samples from January 14 to January 19:

    ```python exec="yes" source="above" session="empty"
    --8<-- "docs/snippets/data.py"

    has_data = (time < np.datetime64("2023-01-14")) | (time >= np.datetime64("2023-01-20"))
    X, y, time = np.column_stack([a, b])[has_data], y[has_data], time[has_data]
    ```

2. Make the splitter, and count the samples of each split:

    ```python exec="yes" source="above" result="text" session="empty"
    from timebasedcv.sklearn import TimeBasedCVSplitter

    cv = TimeBasedCVSplitter(frequency="days", train_size=10, forecast_horizon=3, time_series=time)

    for train, forecast in cv.split():
        print(f"Train: {len(train)}, Forecast: {len(forecast)}")
    ```

3. Keep only the splits that have samples in the two sets:

    ```python exec="yes" source="above" result="text" session="empty"
    splits = [(train, forecast) for train, forecast in cv.split() if len(train) and len(forecast)]
    print(f"{len(splits)} of {cv.get_n_splits()} splits have data")
    ```

4. Give the list to scikit-learn as `cv`:

    ```python exec="yes" source="above" result="text" session="empty"
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import cross_val_score

    print(cross_val_score(Ridge(), X, y, cv=splits).round(2))
    ```
