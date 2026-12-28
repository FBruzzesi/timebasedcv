# Set the start and the end of the period

By default, the period starts at the earliest sample and ends at the latest sample. Set `start_dt` and `end_dt` to use a
different period, for example to keep the last week for a final test.

1. Make the data and the splitter:

    ```python exec="yes" source="above" session="bounds"
    --8<-- "docs/snippets/data.py"
    ```

    ```python exec="yes" source="above" session="bounds"
    from timebasedcv import TimeBasedSplit

    splitter = TimeBasedSplit(frequency="days", train_size=10, forecast_horizon=5)
    ```

2. Give the bounds to `split`. The two bounds are included in the period:

    ```python exec="yes" source="above" result="text" session="bounds"
    from datetime import datetime

    start_dt = datetime(2023, 1, 1)
    end_dt = datetime(2023, 1, 23, 23, 59, 59, 999999)

    for time_train, time_forecast in splitter.split(time, time_series=time, start_dt=start_dt, end_dt=end_dt):
        print(f"Forecast: {time_forecast.min()} to {time_forecast.max()}")
    ```

    `split` never selects a sample that is later than `end_dt`.

3. To count the splits before you make them, use `n_splits_of`. It does not need the data if you give the two bounds:

    ```python exec="yes" source="above" result="text" session="bounds"
    print(splitter.n_splits_of(start_dt=start_dt, end_dt=end_dt))
    ```

!!! warning "A `date` is midnight"

    If the time series contains times, `date(2023, 1, 23)` is the start of January 23. To include all of that day, use the
    last microsecond of the day, as in the example.

## Use a time series with a time zone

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

For the rules of each library, refer to [Bounds](../api/supported-inputs.md#bounds). If the period includes a clock change,
read [Time zones and clock changes](../explanation/time-zones.md).
