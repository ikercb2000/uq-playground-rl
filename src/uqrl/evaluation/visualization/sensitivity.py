"""Paired effects across hyperparameter settings."""

from collections.abc import Mapping

import numpy as np
from matplotlib.axes import Axes
from matplotlib.ticker import NullLocator
from scipy.stats import t

from uqrl.core import Tensor

from ._common import BLUE, INK, array, chart, percent


def _t_half_width(values: np.ndarray, confidence: float) -> float | None:
    """Student t interval across independent seeds, undefined for a single run."""
    n = values.size
    if n < 2:
        return None
    return t.ppf((1 + confidence) / 2, n - 1) * values.std(ddof=1) / np.sqrt(n)


def plot_paired_differences(
    differences: Mapping[str, Tensor],
    *,
    xlabel: str = "Difference",
    ylabel: str = "",
    pooled: str | None = None,
    confidence: float = 0.95,
    color: str = BLUE,
    ax: Axes | None = None,
) -> Axes:
    """Plot each row's mean paired difference with a Student t interval.

    Each value is one independent run's difference between two methods, such as
    the same seed trained with and without a bonus. The runs are drawn in grey
    just below their row, which keeps the first row at the top. The pooled row,
    if named, is drawn as a diamond. A single run has no interval.
    """
    if not differences:
        raise ValueError("Expected at least one row of differences.")
    if not 0 < confidence < 1:
        raise ValueError("confidence must lie between 0 and 1.")
    if pooled is not None and pooled not in differences:
        raise KeyError(f"No row named {pooled!r} to pool.")
    ax = chart(ax, "Paired differences", xlabel, ylabel)
    ax.axvline(0, color=INK, lw=1.4, zorder=1)
    for row, (name, data) in enumerate(differences.items()):
        values = array(data, 1)
        n = values.size
        first = row == 0
        half = _t_half_width(values, confidence)
        if half is not None:
            ax.errorbar(values.mean(), row, xerr=half, fmt="none", color=color, lw=2.2,
                        capsize=5, capthick=2.2, zorder=3)
        ax.plot(values.mean(), row, "D" if name == pooled else "o", ms=9, color=color,
                zorder=4, label=f"Mean, {percent(confidence)} t interval" if first else None)
        ax.plot(values, np.full(n, row + 0.28), "o", ms=4, color="0.6", zorder=2,
                label="Runs" if first else None)
    ax.set_yticks(range(len(differences)), list(differences))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_ylim(len(differences) - 0.4, -0.6)
    ax.grid(False, axis="y")
    ax.legend()
    return ax
