---
icon: lucide/list-checks
---

# Parameters

These parameters set the shape of the splits. [`TimeBasedSplit`][timebasedcv.core.TimeBasedSplit] and
[`TimeBasedCVSplitter`][timebasedcv.sklearn.TimeBasedCVSplitter] have all of them.
[`RollingTimeSplit`][timebasedcv.core.RollingTimeSplit] and [`ExpandingTimeSplit`][timebasedcv.core.ExpandingTimeSplit]
do not have [`window`](#window). You must give each parameter by name.

## `frequency`

* **Type**: `str`
* **Default**: Required

The time unit of all the other parameters. The library does not find it from the data.

The permitted values are `"years"`, `"months"`, `"weeks"`, `"days"`, `"hours"`, `"minutes"`, `"seconds"`,
`"milliseconds"` and `"microseconds"`. For the length of a month, refer to [Months and
years](../explanation/how-splits-are-made.md#months-and-years).

## `train_size`

* **Type**: `int`, 1 or more
* **Default**: Required

The minimum number of time units in the train set. With a rolling [`window`](#window), the train set always has this
size.

## `forecast_horizon`

* **Type**: `int`, 1 or more
* **Default**: Required

The number of time units in the forecast set. With the forward [`mode`](#mode), the last forecast sets can be shorter.

## `gap`

* **Type**: `int`, 0 or more
* **Default**: `0`

The number of time units between the train set and the forecast set.

For the effect, refer to [Gap and stride](../explanation/how-splits-are-made.md#gap-and-stride).

## `stride`

* **Type**: `int`, 0 or more, or `None`
* **Default**: `None`

The number of time units between two splits. `None` and `0` use the value of [`forecast_horizon`](#forecast_horizon).

For the effect, refer to [Gap and stride](../explanation/how-splits-are-made.md#gap-and-stride).

## `window`

* **Type**: `"rolling"` or `"expanding"`
* **Default**: `"rolling"`

The type of train set. A rolling train set has a constant size. An expanding train set becomes larger.

For the effect, refer to [Window](../explanation/how-splits-are-made.md#window).

## `mode`

* **Type**: `"forward"` or `"backward"`
* **Default**: `"forward"`

The direction in which the splits move.

For the effect, refer to [Mode](../explanation/how-splits-are-made.md#mode).
