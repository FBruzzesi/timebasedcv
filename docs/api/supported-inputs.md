# Supported inputs and dependencies

## Libraries

| Library | Data to split | Time series |
|---|---|---|
| pandas | `DataFrame`, `Series` | `Series`, `DatetimeIndex` |
| Polars | `DataFrame`, `Series` | `Series` |
| PyArrow | `Table`, `ChunkedArray` | `ChunkedArray` |
| NumPy | `ndarray` | `ndarray` |
| Dask | `dask.array.Array` | `dask.array.Array` |

[Narwhals](https://narwhals-dev.github.io/narwhals/){:target="_blank"} gives the support for dataframes and series. Lazy
dataframes are not supported.

All the inputs must have the same length. The time series must have one dimension. It is not necessary to sort it.

## Permitted combinations

* All the dataframes and series must come from one library. This includes the time series.
* All the arrays must come from one library: NumPy or Dask.
* You can use dataframes and arrays together, for example pandas and NumPy.

Other combinations cause a `TypeError`. `split` returns each input in its original type.

## Time series

The time series can contain dates or datetimes.

* `split` never selects a sample that has no date.
* If a NumPy or Dask time series contains `NaT`, you must give `start_dt` and `end_dt`.

## Bounds

* If you do not give `start_dt` or `end_dt`, the library uses the minimum or the maximum of the time series.
* For NumPy and Dask, these values become `datetime` objects. The library removes the nanoseconds.
* If the time series contains datetimes, a `date` is midnight in the time zone of the time series.
* If the time series is a `pandas.DatetimeIndex` with a time zone, the two bounds cannot both be a `date`.
* If the time series has a time zone, a `datetime` bound must also have one. If not, the bound must not have one.
* For Polars and PyArrow, the bounds and the time series must have the same time zone.
* NumPy and Dask datetimes have no time zone.

## Dependencies

| Package | Version | Necessary |
|---|---|---|
| [Python](https://www.python.org/){:target="_blank"} | 3.10 or later | Always |
| [narwhals](https://narwhals-dev.github.io/narwhals/){:target="_blank"} | 2.0.0 or later | Always |
| [python-dateutil](https://dateutil.readthedocs.io/en/stable/){:target="_blank"} | 2.8.2 or later | Always |
| [scikit-learn](https://scikit-learn.org/stable/){:target="_blank"} | 1.0.2 or later | Only for `TimeBasedCVSplitter` |

`pip` does not install the dataframe and array libraries with `timebasedcv`. Install the libraries that you use.
