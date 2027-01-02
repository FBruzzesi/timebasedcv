---
icon: lucide/globe
---

# Time zones and clock changes

In many time zones, the clock changes two times each year. One day then has 23 hours, and one day has 25 hours. If your
period includes one of these days, "one day later" has two possible meanings:

* 24 hours later
* the same clock time on the next day

The unit in `frequency` and the Python type of the bounds decide which meaning applies.

## Hours and smaller units

These units follow elapsed time, for all the types of bounds. One hour is always 60 minutes, also when the clock
changes. Thus, the splits are the same as for the same time series in UTC.

The dates of a [`SplitState`][timebasedcv.splitstate.SplitState] stay in the time zone of the start of the period.

## Days and weeks

The library uses the arithmetic of the Python type of the bounds, and the types do not agree:

| Type of the bounds | One day is | Time series that give this type |
|---|---|---|
| `pandas.Timestamp` | Always 24 hours | pandas, and PyArrow with nanoseconds |
| `datetime.datetime` | The same clock time on the next day | Polars, and PyArrow with other units |

One week is seven of these days.

This table applies when the library finds the bounds in the time series. If you give the bounds, their type applies.

Thus, the same data can give different splits in pandas and in Polars.

To get the same splits by days or weeks for all the types, convert the time series to UTC before you split it. UTC has
no clock changes. The cost is that a day then starts at midnight UTC, and not at local midnight.

## Months and years

These units follow the local clock, for all the types of bounds. One month later is the same clock time on the same day
of the next month. If the next month does not have that day, it is the last day of that month.
