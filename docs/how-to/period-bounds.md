---
icon: lucide/calendar-cog
---

# Set the start and the end of the period

```python exec="yes" session="bounds"
--8<-- "docs/snippets/show.py"
```

By default, the period starts at the earliest sample and ends at the latest sample. Set `start_dt` and `end_dt` to use a
different period, for example to keep the last week for a final test.

## Set the two bounds

### Make the data and the splitter

```python exec="yes" source="above" session="bounds"
--8<-- "docs/snippets/data.py:3:"
```

```python exec="yes" source="above" session="bounds"
from timebasedcv import TimeBasedSplit

splitter = TimeBasedSplit(frequency="days", train_size=10, forecast_horizon=5)
```

### Give the bounds to `split`

The period includes the two bounds. [`split`][timebasedcv.core.TimeBasedSplit.split] never selects a sample that is
later than `end_dt`:

```python exec="yes" source="above" result="text" session="bounds"
from datetime import datetime

start_dt = datetime(2023, 1, 1)
end_dt = datetime(2023, 1, 23, 23, 59, 59, 999999)

for train, forecast in splitter.split(time, time_series=time, start_dt=start_dt, end_dt=end_dt):
    print(f"Forecast: {forecast.min()} to {forecast.max()}")
```

### Plot the result

??? example "Code of `plot_splits`"

    ```python exec="yes" source="above" session="bounds"
    --8<-- "docs/snippets/plot_splits.py"
    ```

```python exec="yes" source="above" session="bounds"
import matplotlib.pyplot as plt

splits = splitter.split(time, time_series=time, start_dt=start_dt, end_dt=end_dt)

fig, ax = plt.subplots()
plot_splits(ax, splits, title="Splits until January 23")
ax.axvspan(end_dt, time.max(), facecolor="white", edgecolor="black", linestyle="--")
ax.text(end_dt, 1, " Not used")
```

```python exec="yes" html="yes" session="bounds"
show(fig, alt="Three splits that stop at the end of January 23. A white area with a dashed border shows the data after this date. No split uses it.")
```

### Include all of the last day

If the time series contains times, `date(2023, 1, 23)` is the start of January 23. To include all of that day, use the
last microsecond of the day, as in the example.

## Start the splits at midnight

By default, the first split starts at the time of the earliest sample. All the other dates then have the same time of
day:

```python exec="yes" source="above" result="text" session="bounds"
_, state = next(splitter.split(time, time_series=time, return_splitstate=True))
print(f"Train: {state.train_start} to {state.train_end}")
```

To use calendar days, give a `start_dt` at midnight. A `date` is sufficient:

```python exec="yes" source="above" result="text" session="bounds"
from datetime import date

_, state = next(splitter.split(time, time_series=time, start_dt=date(2023, 1, 1), return_splitstate=True))
print(f"Train: {state.train_start} to {state.train_end}")
```

With `mode="backward"`, the first split stops at the latest sample. In this mode, give an `end_dt` at the last
microsecond of a day, for example `datetime(2023, 1, 30, 23, 59, 59, 999999)`.

## Count the splits

To count the splits before you make them, use [`n_splits_of`][timebasedcv.core.TimeBasedSplit.n_splits_of]. It does not
need the data if you give the two bounds:

```python exec="yes" source="above" result="text" session="bounds"
print(splitter.n_splits_of(start_dt=start_dt, end_dt=end_dt))
```

## Use a time zone

If the time series has a time zone, use the same time zone in the bounds:

=== "pandas"

    ```python exec="yes" source="above" result="text" session="bounds"
    from zoneinfo import ZoneInfo

    import pandas as pd

    rome = ZoneInfo("Europe/Rome")
    time_series = pd.Series(time).dt.tz_localize(rome)

    n_splits = splitter.n_splits_of(
        time_series=time_series,
        start_dt=datetime(2023, 1, 1, tzinfo=rome),
        end_dt=datetime(2023, 1, 23, tzinfo=rome),
    )
    print(n_splits)
    ```

=== "Polars"

    ```python exec="yes" source="above" result="text" session="bounds"
    from zoneinfo import ZoneInfo

    import polars as pl

    rome = ZoneInfo("Europe/Rome")
    time_series = pl.Series(time).dt.replace_time_zone("Europe/Rome")

    n_splits = splitter.n_splits_of(
        time_series=time_series,
        start_dt=datetime(2023, 1, 1, tzinfo=rome),
        end_dt=datetime(2023, 1, 23, tzinfo=rome),
    )
    print(n_splits)
    ```

=== "PyArrow"

    ```python exec="yes" source="above" result="text" session="bounds"
    from zoneinfo import ZoneInfo

    import pyarrow as pa
    import pyarrow.compute as pc

    rome = ZoneInfo("Europe/Rome")
    time_series = pa.chunked_array([pc.assume_timezone(pa.array(time), "Europe/Rome")])

    n_splits = splitter.n_splits_of(
        time_series=time_series,
        start_dt=datetime(2023, 1, 1, tzinfo=rome),
        end_dt=datetime(2023, 1, 23, tzinfo=rome),
    )
    print(n_splits)
    ```

NumPy and Dask datetimes have no time zone.

For the rules of each library, refer to [Bounds](../api/supported-inputs.md#bounds). If the period includes a clock
change, read [Time zones and clock changes](../explanation/time-zones.md).
