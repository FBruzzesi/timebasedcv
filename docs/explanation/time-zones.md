---
icon: lucide/globe
---

# Time zones and clock changes

In many time zones, the clock changes two times each year. One day then has 23 hours, and one day has 25 hours. If your
period includes one of these days, "one day later" has two possible meanings:

* 24 hours later
* the same clock time on the next day

The library uses the arithmetic of the Python type of the bounds, and the types do not agree:

| Type of the bounds | One day is | Time series that give this type |
|---|---|---|
| `pandas.Timestamp` | Always 24 hours | pandas, and PyArrow with nanoseconds |
| `datetime.datetime` | The same clock time on the next day | Polars, and PyArrow with other units |

This table applies when the library finds the bounds in the time series. If you give the bounds, their type applies.

Thus, the same data can give different splits in pandas and in Polars. With `datetime.datetime`, splits by hours or by
smaller units can also have different lengths.

To get the same splits for all the types, convert the time series to UTC before you split it. UTC has no clock changes.
The cost is that a day then starts at midnight UTC, and not at local midnight.
