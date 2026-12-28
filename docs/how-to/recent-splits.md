# Use only the most recent splits

To test a model on the latest data, make the splits from the end of the period. Then stop after the number of splits that
you want.

1. Make the data:

    ```python exec="yes" source="above" session="recent"
    --8<-- "docs/snippets/data.py"
    ```

2. Set `mode="backward"`. The first split then contains the latest samples:

    ```python exec="yes" source="above" session="recent"
    from timebasedcv import TimeBasedSplit

    splitter = TimeBasedSplit(
        frequency="days",
        train_size=10,
        forecast_horizon=5,
        gap=1,
        stride=3,
        mode="backward",
    )
    ```

3. Use `itertools.islice` to stop after 3 splits:

    ```python exec="yes" source="above" result="text" session="recent"
    from itertools import islice

    splits = splitter.split(time, y, time_series=time)

    for time_train, time_forecast, y_train, y_forecast in islice(splits, 3):
        print(f"Train: {len(y_train)} samples, Forecast: {len(y_forecast)} samples")
    ```

??? example "Code to make the plot"

    ```python exec="yes" source="above" session="recent"
    --8<-- "docs/snippets/plot_splits.py"


    splits = splitter.split(time, y, time_series=time)
    fig = plot_splits(islice(splits, 3), title="The 3 most recent splits")
    ```

```python exec="yes" html="yes" session="recent"
print(fig.to_html(full_html=False, include_plotlyjs="cdn", div_id="recent-splits"))
```

For the differences between the two modes, refer to [How splits are made](../explanation/how-splits-are-made.md#mode).
