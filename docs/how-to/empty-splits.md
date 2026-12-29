---
icon: lucide/filter-x
---

# Remove empty splits

```python exec="yes" session="empty"
--8<-- "docs/snippets/show.py"
```

Splits follow the calendar. If a period has no data, a train set or a forecast set can be empty. scikit-learn gives the
score `nan` to these splits.

## Find the empty splits

Make data that has no samples from January 14 to January 19:

```python exec="yes" source="above" session="empty"
--8<-- "docs/snippets/data.py:3:"

has_data = (time < np.datetime64("2023-01-14")) | (time >= np.datetime64("2023-01-20"))
X, y, time = np.column_stack([a, b])[has_data], y[has_data], time[has_data]
```

Make a [`TimeBasedCVSplitter`][timebasedcv.sklearn.TimeBasedCVSplitter], and plot its splits:

??? example "Code of `plot_splits`"

    ```python exec="yes" source="above" session="empty"
    --8<-- "docs/snippets/plot_splits.py"
    ```

```python exec="yes" source="above" session="empty"
import matplotlib.pyplot as plt

from timebasedcv.sklearn import TimeBasedCVSplitter

cv = TimeBasedCVSplitter(frequency="days", train_size=10, forecast_horizon=3, time_series=time)

fig, ax = plt.subplots()
plot_splits(ax, ((time[i], time[j]) for i, j in cv.split()), title="Splits with missing days")
```

```python exec="yes" html="yes" session="empty"
show(fig, alt="Seven splits of data without samples from January 14 to 19. The second split has no forecast samples.")
```

The second split has no forecast set.

## Keep only the splits with data

Make a list of the splits that have samples in the two sets:

```python exec="yes" source="above" result="text" session="empty"
splits = [(train, forecast) for train, forecast in cv.split() if len(train) and len(forecast)]
print(f"{len(splits)} of {cv.get_n_splits()} splits have data")
```

## Use the list in scikit-learn

Give the list to scikit-learn as `cv`:

```python exec="yes" source="above" result="text" session="empty"
from sklearn.linear_model import Ridge
from sklearn.model_selection import cross_val_score

print(cross_val_score(Ridge(), X, y, cv=splits).round(2))
```

A split with very few samples can give an extreme score. To remove these splits also, use a minimum length in the list.
