from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable

    import numpy as np
    from matplotlib.axes import Axes
    from numpy.typing import NDArray

    Times = NDArray[np.datetime64]


def plot_splits(ax: Axes, splits: Iterable[tuple[Times, Times]], title: str) -> None:
    """Plot the time of each sample. Each split is one row."""
    splits = list(splits)
    for number, (train, forecast) in enumerate(splits, start=1):
        ax.plot(train, [number] * len(train), "|", color="C0", markersize=12)
        ax.plot(forecast, [number] * len(forecast), "|", color="C1", markersize=12)

    ax.set(title=title, ylabel="Split", yticks=range(1, len(splits) + 1), ylim=(len(splits) + 0.6, 0.4))
    ax.legend(ax.lines[:2], ["Train", "Forecast"], loc="upper left", bbox_to_anchor=(1, 1))
