# Differences from scikit-learn

The library has two main classes because scikit-learn needs a specific interface, and this interface is not always the
easiest one to use.

| | `TimeBasedSplit` | `TimeBasedCVSplitter` |
|---|---|---|
| `split` returns | The train and forecast data | The train and forecast indices |
| You give the time series to | `split` | The constructor |
| Number of inputs | One or more | `X`, `y` and `groups`, all optional |
| One object for many time series | Yes | No |
| Operates with scikit-learn | No | Yes |

## Why `TimeBasedSplit` returns data

Indices are useful for a library, but a person usually wants the data. `TimeBasedSplit` selects the rows for you, for all
the inputs and in their original types. It can also return the dates of each split.

It needs the time series at each call to `split`. Thus, you can use one object with many datasets.

## Why `TimeBasedCVSplitter` needs the time series first

A [scikit-learn splitter](https://scikit-learn.org/stable/glossary.html#term-CV-splitter){:target="_blank"} must obey
these rules:

* The `split` method accepts only `X`, `y` and `groups`.
* The `split` method returns indices.
* The `get_n_splits` method returns the number of splits, also when it does not get the data.

There is no parameter for a time series, and the number of splits comes from the time series. For this reason, the
constructor must get it. As a result, you must make a new object for each time series.

`TimeBasedCVSplitter` uses `TimeBasedSplit` to make the splits. With the same parameters, the two classes select the same
samples.
