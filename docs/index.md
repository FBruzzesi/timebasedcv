![license-shield](https://img.shields.io/github/license/FBruzzesi/timebasedcv)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
![versions-shield](https://img.shields.io/pypi/pyversions/timebasedcv)

<img src="img/timebasedcv-logo.svg" alt="timebasedcv logo" width=160 height=160 align="right">

# Time based cross validation

**timebasedcv** is a Python library that splits data for cross validation by time period.

---

[Documentation](https://fbruzzesi.github.io/timebasedcv) | [Repository](https://github.com/fbruzzesi/timebasedcv){:target="_blank"} | [Issue Tracker](https://github.com/fbruzzesi/timebasedcv/issues){:target="_blank"}

---

Many splitters count samples. **timebasedcv** counts time units, for example days or months. All the samples of one time
unit stay together, and the train set is always earlier than the forecast set.

The library has two main classes:

* [`TimeBasedSplit`](api/timebasedcv.md#timebasedcv.core.TimeBasedSplit) returns the train and forecast data.
* [`TimeBasedCVSplitter`](api/sklearn.md#timebasedcv.sklearn.TimeBasedCVSplitter) returns indices, for use with
    scikit-learn.

The two classes accept data from pandas, Polars, PyArrow, NumPy and Dask. They return each input in its original type.

!!! warning "This library is experimental"

    Some cases can fail. If you find a problem,
    [open an issue](https://github.com/FBruzzesi/timebasedcv/issues/new){:target="_blank"}.

## Install the library

```bash
python -m pip install timebasedcv
```

For other procedures, refer to [Installation](installation.md).

## Find the correct page

| Your goal | Section |
|---|---|
| Learn the library, step by step | [Tutorial](tutorial/first-cross-validation.md) |
| Do a specific task | How-to guides, for example [Tune a scikit-learn model](how-to/scikit-learn.md) |
| Find a parameter, a type or a method | Reference, for example [Parameters](api/parameters.md) |
| Understand how the library operates | Explanation, for example [How splits are made](explanation/how-splits-are-made.md) |

## License

The project has an [MIT License](https://github.com/FBruzzesi/timebasedcv/blob/main/LICENSE){:target="_blank"}.
