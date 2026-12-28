# Installation

You must have Python 3.10 or later.

Install **timebasedcv** with one of these procedures:

=== "PyPI (recommended)"

    ```bash
    python -m pip install timebasedcv
    ```

=== "Git"

    ```bash
    python -m pip install git+https://github.com/FBruzzesi/timebasedcv.git
    ```

=== "Local clone"

    ```bash
    git clone https://github.com/FBruzzesi/timebasedcv.git
    cd timebasedcv
    python -m pip install .
    ```

To use `TimeBasedCVSplitter`, install scikit-learn also:

```bash
python -m pip install "timebasedcv[scikit-learn]"
```

For the list of dependencies, refer to [Supported inputs and dependencies](api/supported-inputs.md#dependencies).
