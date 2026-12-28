# Parameters

These parameters set the shape of the splits. `TimeBasedSplit` and `TimeBasedCVSplitter` have all of them.
`RollingTimeSplit` and `ExpandingTimeSplit` do not have `window`. You must give each parameter by name.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `frequency` | `str` | Required | The time unit of all the other parameters. The library does not find it from the data. |
| `train_size` | `int`, 1 or more | Required | The minimum number of time units in the train set. |
| `forecast_horizon` | `int`, 1 or more | Required | The number of time units in the forecast set. |
| `gap` | `int`, 0 or more | `0` | The number of time units between the train set and the forecast set. |
| `stride` | `int`, 0 or more, or `None` | `None` | The number of time units between two splits. `None` and `0` use the value of `forecast_horizon`. |
| `window` | `"rolling"` or `"expanding"` | `"rolling"` | A rolling train set has a constant size. An expanding train set becomes larger. |
| `mode` | `"forward"` or `"backward"` | `"forward"` | The direction in which the splits move. |

The permitted values of `frequency` are `"years"`, `"months"`, `"weeks"`, `"days"`, `"hours"`, `"minutes"`, `"seconds"`,
`"milliseconds"` and `"microseconds"`.

For the effect of each parameter, read [How splits are made](../explanation/how-splits-are-made.md).
