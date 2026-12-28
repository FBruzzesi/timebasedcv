# How splits are made

The library makes splits in two steps. First, it calculates the dates of each split from the start and the end of the
period. Then it selects the samples between these dates. Thus, the number of samples has no effect on the dates.

## The four dates of a split

Each split has four dates:

```text
train_start          train_end     forecast_start     forecast_end
     |==================|/////////////////|******************|
          train_size            gap          forecast_horizon
```

The start of each set is included, and the end is not included. After each split, the dates move by `stride`.
There is one exception: `train_start` does not move if the window is expanding.

If `stride` is smaller than `forecast_horizon`, the forecast sets overlap. If it is larger, some samples are in no
forecast set. By default the two values are equal, and each forecast set starts where the previous one stops.

??? example "Code to make the plots on this page"

    ```python exec="yes" source="above" session="splits"
    --8<-- "docs/snippets/data.py"
    ```

    ```python exec="yes" source="above" session="splits"
    --8<-- "docs/snippets/plot_splits.py"
    ```

    ```python exec="yes" source="above" session="splits"
    from timebasedcv import TimeBasedSplit


    def plot_config(title, **config):
        splitter = TimeBasedSplit(frequency="days", train_size=10, forecast_horizon=5, gap=1, stride=3, **config)
        return plot_splits(splitter.split(time, y, time_series=time), title=title)
    ```

## Window

The `window` parameter controls the start of the train set.

* With `"rolling"`, the train set has a constant size. The model forgets old data.
* With `"expanding"`, the train set always starts at the start of the period. It becomes larger, and the model uses all
    the past data.

The forecast sets are the same for the two windows.

```python exec="yes" html="yes" session="splits"
for window in ("rolling", "expanding"):
    fig = plot_config(f"window = {window}", window=window)
    print(fig.to_html(full_html=False, include_plotlyjs="cdn", div_id=f"window-{window}"))
```

[`RollingTimeSplit`](../api/timebasedcv.md#timebasedcv.core.RollingTimeSplit) and
[`ExpandingTimeSplit`](../api/timebasedcv.md#timebasedcv.core.ExpandingTimeSplit) are `TimeBasedSplit` with a constant
`window`.

## Mode

The `mode` parameter controls the direction.

* With `"forward"`, the first split is at the start of the period, and the splits move to the end.
* With `"backward"`, the first split is at the end of the period, and the splits move to the start.

```python exec="yes" html="yes" session="splits"
for mode in ("forward", "backward"):
    fig = plot_config(f"mode = {mode}", mode=mode)
    print(fig.to_html(full_html=False, include_plotlyjs="cdn", div_id=f"mode-{mode}"))
```

The direction is not the only difference:

* In forward mode, the last forecast sets can be shorter than `forecast_horizon`, because the period stops before.
* In backward mode, each forecast set has the full `forecast_horizon`. But with a rolling window, the oldest samples can be
    in no split.

Thus, the two modes can give a different number of splits.

## Months and years

Months and years do not have a constant number of days. The library adds calendar months: one month after January 15 is
February 15. If the day does not exist, the library uses the last day of the month. One month after January 31 is
February 28, or February 29 in a leap year. The subsequent dates keep the new day:
after February 28, the next date is March 28 and not March 31.
