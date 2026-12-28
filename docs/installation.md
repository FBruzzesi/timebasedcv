# Installation 💻

**timebasedcv** is a published Python package on [pypi](https://pypi.org/project/timebasedcv){:target="_blank"},
therefore it can be installed directly via pip, as well as from source using pip and git, or with a local clone:

=== "pip (suggested)"

    ```bash
    python -m pip install timebasedcv
    ```

=== "pip + source/git"

    ```bash
    python -m pip install git+https://github.com/FBruzzesi/timebasedcv.git
    ```

=== "local clone"

    ```bash
    git clone https://github.com/FBruzzesi/timebasedcv.git
    cd timebasedcv
    python -m pip install .
    ```

## Dependencies 👏

!!! info
    The minimum Python version supported is 3.10.

* The only two dependencies are [`narwhals>=2.0.0`](https://narwhals-dev.github.io/narwhals/){:target="_blank"}
    and [`python-dateutil>=2.8.2`](https://dateutil.readthedocs.io/en/stable/){:target="_blank"}.
    **Narwhals** allows to have a compatibility layer between polars, pandas and other dataframe libraries.
    Therefore, as long as narwhals supports such dataframe object, we will as well.

* [`numpy>=1.21.3`](https://numpy.org/doc/stable/index.html){:target="_blank"} and
    [`dask`](https://docs.dask.org/en/stable/array.html){:target="_blank"} arrays are supported, but neither library is
    installed with the package.

* Since **v0.2.0**, in order to use `TimeBasedCVSplitter`, [`scikit-learn>=1.0.2`](https://scikit-learn.org/stable/){:target="_blank"}
    is required, nevertheless it is not a direct dependency of the package.
