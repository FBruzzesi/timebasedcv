---
icon: lucide/history
---

# Use only the most recent splits

```python exec="yes" session="recent"
--8<-- "docs/snippets/show.py"
```

To test a model on the latest data, make the splits from the end of the period. Then stop after the number of splits
that you want.

## Make the splits from the end

Make the data:

```python exec="yes" source="above" session="recent"
--8<-- "docs/snippets/data.py:3:"
```

Set [`mode`](../api/parameters.md#mode) to `"backward"`. The first split then contains the latest samples:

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

## Stop after some splits

[`split`][timebasedcv.core.TimeBasedSplit.split] returns a generator. Use
[`itertools.islice`](https://docs.python.org/3/library/itertools.html#itertools.islice){:target="_blank"} to stop after
3 splits:

```python exec="yes" source="above" result="text" session="recent"
from itertools import islice

for train, forecast in islice(splitter.split(time, time_series=time), 3):
    print(f"Train: {len(train)} samples, Forecast: {len(forecast)} samples")
```

## Plot the splits

??? example "Code of `plot_splits`"

    ```python exec="yes" source="above" session="recent"
    --8<-- "docs/snippets/plot_splits.py"
    ```

```python exec="yes" source="above" session="recent"
import matplotlib.pyplot as plt

fig, ax = plt.subplots()
plot_splits(ax, islice(splitter.split(time, time_series=time), 3), title="The 3 most recent splits")
ax.set_xlim(time.min(), time.max())
```

```python exec="yes" html="yes" session="recent"
show(fig, alt="Three splits. The first one ends at the end of January, and each subsequent split is three days earlier.")
```

For the differences between the two modes, refer to [How splits are made](../explanation/how-splits-are-made.md#mode).
