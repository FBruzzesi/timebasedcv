<img src="https://raw.githubusercontent.com/FBruzzesi/timebasedcv/main/docs/img/timebasedcv-logo.svg" alt="timebasedcv logo" width=185 height=185 align="right">

![license-shield](https://img.shields.io/github/license/FBruzzesi/timebasedcv)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
![versions-shield](https://img.shields.io/pypi/pyversions/timebasedcv)

# Time based cross validation

**timebasedcv** is a Python library that splits data for cross validation by time period.

---

[Documentation](https://fbruzzesi.github.io/timebasedcv) | [Repository](https://github.com/fbruzzesi/timebasedcv) | [Issue Tracker](https://github.com/fbruzzesi/timebasedcv/issues)

---

Many splitters count samples. **timebasedcv** counts time units, for example days or months. All the samples of one time
unit stay together, and the train set is always earlier than the forecast set.

The library has two main classes:

* `TimeBasedSplit` returns the train and forecast data.
* `TimeBasedCVSplitter` returns indices, for use with scikit-learn.

The two classes accept data from pandas, Polars, PyArrow, NumPy and Dask.

> **This library is experimental.** Some cases can fail. If you find a problem,
> [open an issue](https://github.com/FBruzzesi/timebasedcv/issues/new).

## Installation

```bash
python -m pip install timebasedcv
```

## Example

The code is the same for each library, and `split` returns the type that you give:

```python
import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa

from timebasedcv import TimeBasedSplit

hours = np.arange("2023-01-01", "2023-02-01", dtype="datetime64[h]").astype("datetime64[us]")
data = {"time": hours, "a": np.arange(len(hours))}

splitter = TimeBasedSplit(frequency="days", train_size=10, forecast_horizon=5, gap=1, stride=3)

for df in (pd.DataFrame(data), pl.DataFrame(data), pa.table(data)):
    for train, forecast in splitter.split(df, time_series=df["time"]):
        print(f"{type(train)}: train {train.shape}, forecast {forecast.shape}")
```

You can also use NumPy and Dask arrays.

## Documentation

* [Tutorial](https://fbruzzesi.github.io/timebasedcv/tutorial/first-cross-validation/): learn the library step by step.
* [How-to guides](https://fbruzzesi.github.io/timebasedcv/how-to/scikit-learn/): do a specific task.
* [Reference](https://fbruzzesi.github.io/timebasedcv/api/): find a parameter, a type or a method.
* [Explanation](https://fbruzzesi.github.io/timebasedcv/explanation/how-splits-are-made/): understand how the library
    operates.

## Contributing

Read the [contributing guide](https://fbruzzesi.github.io/timebasedcv/contribute/).

## License

The project has an [MIT License](https://github.com/FBruzzesi/timebasedcv/blob/main/LICENSE).
