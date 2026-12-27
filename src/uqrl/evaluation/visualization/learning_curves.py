"""Learning curves across independent training runs."""

import numpy as np
from matplotlib.axes import Axes

from uqrl.core import Tensor

from ._common import BLUE, array, chart, percent


def plot_learning_curve(
    frames: Tensor,
    values: Tensor,
    *,
    ylabel: str = "Mean return",
    label: str = "Mean",
    color: str = BLUE,
    confidence: float = 0.95,
    show_runs: bool = False,
    ax: Axes | None = None,
) -> Axes:
    """Plot [steps] or [seeds, steps] with a pointwise percentile bootstrap band.

    Each row must represent an independent run at the same checkpoints.
    A single run has no confidence band. Reuse ax to compare methods.
    """
    x, y = array(frames, 1), array(values)
    if y.ndim not in (1, 2) or y.shape[-1] != x.size:
        raise ValueError("Expected one value per checkpoint and run.")
    if not 0 < confidence < 1:
        raise ValueError("confidence must lie between 0 and 1.")
    runs = np.atleast_2d(y)
    mean = runs.mean(axis=0)
    ax = chart(ax, "Learning curve", "Training frames", ylabel)
    if len(runs) > 1:
        if show_runs:
            ax.plot(x, runs.T, lw=1, color=color, alpha=0.25)
        # Resample entire training runs with replacement, keeping time order.
        n = len(runs)
        weights = np.random.default_rng(42).multinomial(n, np.full(n, 1 / n), size=2000)
        tail = (1 - confidence) / 2
        lower, upper = np.quantile(weights @ runs / n, [tail, 1 - tail], axis=0)
        ax.fill_between(
            x,
            lower,
            upper,
            color=color,
            alpha=0.15,
            label=f"{percent(confidence)} bootstrap CI ({n} runs)",
        )
    ax.plot(x, mean, "o-", color=color, lw=2, ms=4, label=label)
    ax.legend()
    return ax
