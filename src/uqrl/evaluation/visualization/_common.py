"""Plotting helpers shared by the evaluation figures."""

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.axes import Axes

from uqrl.core import Tensor

BLUE = "#215daa"
TEAL = "#008474"
ORANGE = "#c45323"
INK = "#162c45"


def array(data: Tensor, ndim: int | None = None) -> np.ndarray:
    """Convert finite tensor data at the plotting boundary."""
    values = data.detach().cpu().double().numpy()
    if not values.size or not np.isfinite(values).all():
        raise ValueError("Expected finite, non-empty plot data.")
    if ndim is not None and values.ndim != ndim:
        raise ValueError(f"Expected {ndim} dimensions, got {values.ndim}.")
    return values


def chart(ax: Axes | None, title: str, xlabel: str, ylabel: str) -> Axes:
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4.3), layout="constrained")
    ax.set_title(title, loc="left", color=INK, weight="bold", pad=14)
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#bccbd7")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e2e9ef")
    return ax


def visits_axis(ax: Axes) -> None:
    # Preserve the prior at zero and show long training runs on the same axis.
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xlim(left=0)
