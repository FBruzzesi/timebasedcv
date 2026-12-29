---
icon: lucide/clock
---

# Why split by time

```python exec="yes" session="why"
--8<-- "docs/snippets/show.py"
```

Cross validation estimates how a model operates on new data. For data that changes with time, "new" means "later". If a
model trains on samples that are later than its test samples, it uses information from the future. This problem is a
data leak, and it makes the score too good.

## Samples are not time units

The scikit-learn
[`TimeSeriesSplit`](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html){:target="_blank"}
keeps the order of the samples, but it counts samples. This is correct if each time unit has the same number of samples.

Frequently this is not true. A shop can have 5 orders on Monday and 500 orders on Saturday. If you count samples:

* A split can divide one day into two parts, with some orders in the train set and other orders in the test set.
* The test set can be some hours long in one split and many days long in a different split.

??? example "Code to make the plot"

    ```python exec="yes" source="above" session="why"
    --8<-- "docs/snippets/plot_splits.py"
    ```

    ```python exec="yes" source="above" session="why"
    from datetime import date

    import numpy as np
    import matplotlib.pyplot as plt
    from sklearn.model_selection import TimeSeriesSplit

    from timebasedcv import ExpandingTimeSplit

    rng = np.random.default_rng(seed=42)
    orders = [5, 8, 12, 20, 60, 100, 40, 5, 8, 12, 20, 60, 100, 40]  # two weeks, from Monday to Sunday
    days = np.repeat(np.arange("2023-01-02", "2023-01-16", dtype="datetime64[D]"), orders)
    time = np.sort(days + rng.integers(0, 24 * 60, size=days.size).astype("timedelta64[m]"))

    by_samples = ((time[train], time[test]) for train, test in TimeSeriesSplit(n_splits=5).split(time))
    splitter = ExpandingTimeSplit(frequency="days", train_size=4, forecast_horizon=2)
    by_time = splitter.split(time, time_series=time, start_dt=date(2023, 1, 2))

    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    plot_splits(axes[0], by_samples, title="Splits by samples: TimeSeriesSplit")
    plot_splits(axes[1], by_time, title="Splits by time: ExpandingTimeSplit")
    for ax in axes:
        ax.set_xticks(np.arange("2023-01-02", "2023-01-17", dtype="datetime64[D]"))
        ax.set_xticklabels([*"MTWTFSS" * 2, ""])
        ax.grid(axis="x", color="gray")
    ```

Each vertical line is midnight:

```python exec="yes" html="yes" session="why"
show(fig, alt="Two plots of splits for two weeks of orders. TimeSeriesSplit starts and stops its test sets in the middle of a day. ExpandingTimeSplit always starts and stops at midnight.")
```

## Time periods solve the two problems

`timebasedcv` counts time units. You specify, for example, 30 days to train and 7 days to forecast. All the samples of a
time unit then go in the same set, and each split asks the same question: "how good is the forecast for the next 7
days?"

By default, a day of a split starts at the time of the earliest sample. The plot uses a `start_dt` at midnight, to
[start the splits at midnight](../how-to/period-bounds.md#start-the-splits-at-midnight).

This method has a cost. The number of samples is different in each split, and a period without data gives an
[empty split](../how-to/empty-splits.md).

## A gap can be necessary

In production, the data of yesterday is not always available today. If you ignore this delay, the cross validation is
easier than the real task. A [`gap`](../api/parameters.md#gap) between the train set and the forecast set represents
this delay.
