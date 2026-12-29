---
icon: lucide/layers
---

# How splits are made

```python exec="yes" session="splits"
--8<-- "docs/snippets/show.py"
```

The library makes splits in two steps. First, it calculates the dates of each split from the start and the end of the
period. Then it selects the samples between these dates. Thus, the number of samples has no effect on the dates.

## The four dates of a split

Each split has four dates:

```text
train_start          train_end     forecast_start     forecast_end
     |==================|/////////////////|******************|
          train_size            gap          forecast_horizon
```

The start of each set is included, and the end is not included. After each split, the dates move by
[`stride`](../api/parameters.md#stride). There is one exception: `train_start` does not move if the window is expanding.

??? example "Code to make the plots on this page"

    ```python exec="yes" source="above" session="splits"
    --8<-- "docs/snippets/data.py:3:"
    ```

    ```python exec="yes" source="above" session="splits"
    --8<-- "docs/snippets/plot_splits.py"
    ```

    ```python exec="yes" source="above" session="splits"
    import matplotlib.pyplot as plt

    from timebasedcv import TimeBasedSplit


    def plot_configs(*configs):
        """Plot the splits of each configuration, one plot below the other."""
        fig, axes = plt.subplots(len(configs), 1, figsize=(8, 3 * len(configs)), sharex=True)
        for ax, config in zip(axes, configs):
            parameters = {"train_size": 10, "forecast_horizon": 5, "gap": 1, "stride": 3} | config
            splitter = TimeBasedSplit(frequency="days", **parameters)
            title = ", ".join(f"{name} = {value}" for name, value in config.items())
            plot_splits(ax, splitter.split(time, time_series=time), title=title)
        return fig
    ```

## The start of the first split

In forward mode, the first split starts at the earliest sample, and not at midnight. If this sample is at 03:49, each
day of the splits starts at 03:49 and stops at 03:49 on the next day.

If you want calendar days, give a `start_dt` at midnight. Refer to
[Start the splits at midnight](../how-to/period-bounds.md#start-the-splits-at-midnight).

## Gap and stride

The [`gap`](../api/parameters.md#gap) moves the forecast set away from the train set. It does not change the train set.

```python exec="yes" html="yes" session="splits"
show(plot_configs({"gap": 0}, {"gap": 4}), alt="Two plots. With gap 0, the forecast set starts immediately after the train set. With gap 4, there is an empty space of four days.")
```

The [`stride`](../api/parameters.md#stride) controls the overlap of the forecast sets:

* If it is smaller than [`forecast_horizon`](../api/parameters.md#forecast_horizon), the forecast sets overlap.
* If it is equal, each forecast set starts where the previous one stops. This is the default.
* If it is larger, some samples are in no forecast set.

```python exec="yes" html="yes" session="splits"
show(plot_configs({"stride": 2}, {"stride": 5}, {"stride": 8}), alt="Three plots with stride 2, 5 and 8, and a forecast horizon of 5 days. A larger stride gives fewer splits.")
```

## Window

The [`window`](../api/parameters.md#window) parameter controls the start of the train set.

* With `"rolling"`, the train set has a constant size. The model forgets old data.
* With `"expanding"`, the train set always starts at the start of the period. It becomes larger, and the model uses all
    the past data.

The forecast sets are the same for the two windows. To see how the window changes the error of a model, do the tutorial
[Compare rolling and expanding windows](../tutorial/compare-windows.md).

```python exec="yes" html="yes" session="splits"
show(plot_configs({"window": "rolling"}, {"window": "expanding"}), alt="Two plots. The rolling train sets have a constant length. The expanding train sets all start on January 1.")
```

[`RollingTimeSplit`][timebasedcv.core.RollingTimeSplit] and [`ExpandingTimeSplit`][timebasedcv.core.ExpandingTimeSplit]
are [`TimeBasedSplit`][timebasedcv.core.TimeBasedSplit] with a constant `window`.

## Mode

The [`mode`](../api/parameters.md#mode) parameter controls the direction.

* With `"forward"`, the first split is at the start of the period, and the splits move to the end.
* With `"backward"`, the first split is at the end of the period, and the splits move to the start.

```python exec="yes" html="yes" session="splits"
show(plot_configs({"mode": "forward"}, {"mode": "backward"}), alt="Two plots. The forward splits start on January 1 and the last one is short. The backward splits start at the end of January and are all complete.")
```

The direction is not the only difference:

* In forward mode, the last forecast sets can be shorter than
    [`forecast_horizon`](../api/parameters.md#forecast_horizon), because the period stops before.
* In backward mode, each forecast set has the full `forecast_horizon`. But with a rolling window, the oldest samples can
    be in no split.

Thus, the two modes can give a different number of splits.

## Months and years

Months and years do not have a constant number of days. The library adds calendar months: one month after January 15 is
February 15. If the day does not exist, the library uses the last day of the month. One month after January 31 is
February 28, or February 29 in a leap year. The subsequent dates keep the new day:
after February 28, the next date is March 28 and not March 31.
