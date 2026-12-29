from __future__ import annotations

import base64
import io
from typing import TYPE_CHECKING

import matplotlib.pyplot  # noqa: ICN001  # `plt` would hide a missing import in the page
from cycler import cycler

if TYPE_CHECKING:
    from matplotlib.figure import Figure

matplotlib.use("Agg")
matplotlib.rcParams.update(
    {
        "axes.axisbelow": True,
        "axes.edgecolor": "white",
        "axes.facecolor": "#E5ECF6",
        "axes.grid": True,
        # The two colors have a different hue and a different lightness, so all readers can identify them.
        "axes.prop_cycle": cycler(color=["#003F6B", "#D55E00"]),
        "date.converter": "concise",
        "figure.constrained_layout.use": True,
        "figure.figsize": (8, 3.5),
        "grid.color": "white",
    }
)


def show(fig: Figure, alt: str) -> None:
    """Add a figure to the page as a static image.

    Arguments:
        fig: The figure to show. The function closes it.
        alt: The description of the figure for screen readers.
    """
    buffer = io.BytesIO()
    # Lossless WebP is up to 100 times smaller than SVG here, because the plots contain many samples.
    fig.savefig(buffer, format="webp", dpi=150, pil_kwargs={"lossless": True})
    matplotlib.pyplot.close(fig)
    data = base64.b64encode(buffer.getvalue()).decode()
    print(f'<img src="data:image/webp;base64,{data}" alt="{alt}">')  # noqa: T201  # The build adds the output to the page
