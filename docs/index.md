---
icon: lucide/calendar-range
---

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

* [`TimeBasedSplit`][timebasedcv.core.TimeBasedSplit] returns the train and forecast data.
* [`TimeBasedCVSplitter`][timebasedcv.sklearn.TimeBasedCVSplitter] returns indices, for use
    with scikit-learn.

The two classes accept data from pandas, Polars, PyArrow, NumPy and Dask.
[`TimeBasedSplit`][timebasedcv.core.TimeBasedSplit] returns each input in its original type.

!!! warning "This library is experimental"

    Some cases can fail. If you find a problem,
    [open an issue](https://github.com/FBruzzesi/timebasedcv/issues/new){:target="_blank"}.

## Installation

```bash
python -m pip install timebasedcv
```

The package is on [PyPI](https://pypi.org/project/timebasedcv/){:target="_blank"}. It is a pure Python library: there is
nothing to compile, and it operates on all platforms with Python 3.10 or later.

It has two dependencies, and `pip` installs them for you:

* [narwhals](https://narwhals-dev.github.io/narwhals/){:target="_blank"} 2.0.0 or later, to support many dataframe
    libraries.
* [python-dateutil](https://dateutil.readthedocs.io/en/stable/){:target="_blank"} 2.8.2 or later, to calculate dates.

`pip` does not install the dataframe and array libraries. Install the libraries that you use.

[`TimeBasedCVSplitter`][timebasedcv.sklearn.TimeBasedCVSplitter] also needs
[scikit-learn](https://scikit-learn.org/stable/){:target="_blank"} 1.0.2 or later:

```bash
python -m pip install "timebasedcv[scikit-learn]"
```

## Find the correct page

| Your goal | Section |
|---|---|
| Learn the library, step by step | [Tutorials](tutorial/index.md). Start with [Your first time-based cross validation](tutorial/first-cross-validation.md) |
| Do a specific task | [How-to guides](how-to/index.md), for example [Tune a scikit-learn model](how-to/scikit-learn.md) |
| Find a parameter, a type or a method | [Reference](api/index.md), for example [Parameters](api/parameters.md) |
| Understand how the library operates | [Explanation](explanation/index.md), for example [How splits are made](explanation/how-splits-are-made.md) |

## License

The project has an [MIT License](https://github.com/FBruzzesi/timebasedcv/blob/main/LICENSE){:target="_blank"}.
