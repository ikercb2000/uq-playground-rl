"""Plotting helpers shared by the evaluation figures."""

from shutil import which

import numpy as np
import scienceplots  # noqa: F401  Registers the "science" styles with matplotlib.
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from matplotlib.colors import to_hex

from uqrl.core import Tensor

BLUE = "#257de0"
RED = "#ec4647"
TEAL = "#008474"
ORANGE = "#c45323"
INK = "#162c45"

# Use the saturated tab20 colours before their lighter counterparts.
COMPARISON_COLORS = tuple(
    to_hex(color) for offset in (0, 1) for color in plt.cm.tab20.colors[offset::2]
)
HEATMAP_CMAP = "viridis"

# SciencePlots targets 3.5-inch figures; these figures are about twice as wide.
SIZES = {"font.size": 10, "axes.titlesize": 11, "legend.fontsize": 9}


def apply_style() -> None:
    """Use the SciencePlots look, rendering text with LaTeX only when it is installed."""
    styles = ["science", "grid"] if which("latex") else ["science", "grid", "no-latex"]
    plt.style.use([*styles, SIZES])


def percent(value: float) -> str:
    """Format a share for labels; LaTeX would read a bare % as a comment."""
    text = f"{value:.0%}"
    return text.replace("%", r"\%") if plt.rcParams["text.usetex"] else text


def heatmap_text(level: float) -> str:
    """Keep annotations legible on the dark and light ends of the heatmap."""
    return "white" if level < 0.55 else "#071725"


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
    ax.set_title(title, loc="left")
    ax.set(xlabel=xlabel, ylabel=ylabel)
    return ax


def visits_axis(ax: Axes) -> None:
    # Preserve the prior at zero and show long training runs on the same axis.
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xlim(left=0)
