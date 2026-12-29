---
icon: lucide/refresh-cw
---

# Retrain a model only when necessary

```python exec="yes" session="retrain"
--8<-- "docs/snippets/show.py"
```

Training can be slow. This guide shows how to train a model one time for each week, and not for each split. To do this,
use the dates of each split.

## Prepare the data

Make the data:

```python exec="yes" source="above" session="retrain"
--8<-- "docs/snippets/data.py:3:"
```

Put the data in the types of your library:

=== "pandas"

    ```python exec="yes" source="above" session="retrain"
    import pandas as pd

    df = pd.DataFrame({"time": time, "a": a, "b": b, "y": y})
    X, target, time_series = df[["a", "b"]], df["y"], df["time"]
    ```

=== "Polars"

    ```python exec="yes" source="above" session="retrain"
    import polars as pl

    df = pl.DataFrame({"time": time, "a": a, "b": b, "y": y})
    X, target, time_series = df.select("a", "b"), df["y"], df["time"]
    ```

=== "PyArrow"

    ```python exec="yes" source="above" session="retrain"
    import pyarrow as pa

    table = pa.table({"time": time, "a": a, "b": b, "y": y})
    X, target, time_series = table.select(["a", "b"]), table["y"], table["time"]
    ```

=== "NumPy"

    ```python exec="yes" source="above" session="retrain"
    X, target, time_series = np.column_stack([a, b]), y, time
    ```

=== "Dask"

    ```python exec="yes" source="above" session="retrain"
    import dask.array as da

    X = da.from_array(np.column_stack([a, b]), chunks=500)
    target = da.from_array(y, chunks=500)
    time_series = da.from_array(time, chunks=500)
    ```

## Get the dates of each split

Make the splitter:

```python exec="yes" source="above" session="retrain"
from timebasedcv import TimeBasedSplit

splitter = TimeBasedSplit(frequency="days", train_size=10, forecast_horizon=5, gap=1, stride=3)
```

Set `return_splitstate=True`. Then [`split`][timebasedcv.core.TimeBasedSplit.split] also returns a
[`SplitState`][timebasedcv.splitstate.SplitState], which contains the dates of the split:

```python exec="yes" source="above" result="text" session="retrain"
for _, state in splitter.split(X, target, time_series=time_series, return_splitstate=True):
    print(f"Train: {state.train_start:%d %b} to {state.train_end:%d %b}")
```

## Train the model when the week changes

Compare the week of each split with the week of the last training. Train the model only if the week is new:

```python exec="yes" source="above" result="text" session="retrain"
from sklearn.linear_model import Ridge

model = Ridge()
trained_week = None
scores, is_trained = [], []

for data, state in splitter.split(X, target, time_series=time_series, return_splitstate=True):
    X_train, X_forecast, y_train, y_forecast = data

    week = state.train_start.isocalendar()[:2]
    is_trained.append(week != trained_week)
    if week != trained_week:
        model.fit(X_train, y_train)
        trained_week = week

    scores.append(model.score(X_forecast, y_forecast))

print(f"{sum(is_trained)} trainings for {len(scores)} splits")
```

## Compare the scores

Plot the scores to see if the older models are worse:

```python exec="yes" source="above" session="retrain"
import matplotlib.pyplot as plt

fig, ax = plt.subplots()
bars = ax.bar(range(1, len(scores) + 1), scores, color=["C0" if new else "tab:gray" for new in is_trained])
ax.set(title="Score of each split", xlabel="Split", ylabel="R2 score")
ax.legend([bars[0], bars[is_trained.index(False)]], ["New model", "Model of a previous split"], loc="lower right")
```

```python exec="yes" html="yes" session="retrain"
show(fig, alt="Bar plot of the R2 score of each split. Splits 1, 2, 4 and 6 use a new model, and the other splits use the model of a previous split. The heights are similar.")
```
