"""Uncertainty, transition posteriors and estimation error."""

import numpy as np
from matplotlib.axes import Axes
from scipy.stats import beta

from uqrl.core import Tensor, TensorTree
from uqrl.uncertainty.measures import credible_interval

from ._common import BLUE, INK, ORANGE, TEAL, array, chart, visits_axis


def plot_uncertainty_curves(
    visits: Tensor,
    parts: TensorTree,
    *,
    ylabel: str = "Entropy (nats)",
    ax: Axes | None = None,
) -> Axes:
    """Plot one total, aleatoric and epistemic estimate per checkpoint."""
    x = array(visits, 1)
    ax = chart(ax, "Uncertainty over time", "Observations", ylabel)
    for name, color, style in (
        ("total", BLUE, "-"),
        ("aleatoric", TEAL, "--"),
        ("epistemic", ORANGE, "-."),
    ):
        ax.plot(
            x,
            array(parts[name], 1),
            style,
            lw=2.2,
            color=color,
            label=name.capitalize(),
        )
    visits_axis(ax)
    ax.legend(frameon=False)
    return ax


def _history(visits: Tensor, alpha: Tensor, outcome: int, truth: float | None):
    x, a = array(visits, 1), array(alpha, 2)
    if len(a) != len(x) or (a <= 0).any() or a.shape[1] < 2:
        raise ValueError(
            "Expected positive [checkpoints, outcomes] concentrations with at least two outcomes."
        )
    if not 0 <= outcome < a.shape[1]:
        raise IndexError("Outcome outside the posterior.")
    if truth is not None and not 0 <= truth <= 1:
        raise ValueError("Expected a reference probability in [0, 1].")
    return x, a


def plot_posterior_distributions(
    visits: Tensor,
    alpha: Tensor,
    outcome: int,
    *,
    truth: float | None = None,
    ax: Axes | None = None,
) -> Axes:
    """Show marginal Beta densities for selected [checkpoints, outcomes] rows."""
    x, a = _history(visits, alpha, outcome, truth)
    ax = chart(
        ax, f"Posterior for outcome {outcome}", "Transition probability", "Density"
    )
    # Include quantiles to resolve sharply concentrated modes away from the endpoints.
    for n, first, rest in zip(
        x, a[:, outcome], np.delete(a, outcome, axis=1).sum(axis=1), strict=True
    ):
        marginal = beta(first, rest)
        grid = np.unique(
            np.r_[np.linspace(0, 1, 1001), marginal.ppf(np.linspace(0.001, 0.999, 201))]
        )
        density = marginal.pdf(grid)
        density[~np.isfinite(density)] = np.nan
        ax.plot(grid, density, lw=2, label=f"{n:g} visits")
    if truth is not None:
        ax.axvline(truth, color=INK, ls="--", label="True probability")
    ax.set(xlim=(0, 1), ylim=(0, None))
    ax.legend(frameon=False)
    return ax


def plot_credible_interval(
    visits: Tensor,
    alpha: Tensor,
    outcome: int,
    *,
    level: float = 0.95,
    truth: float | None = None,
    ax: Axes | None = None,
) -> Axes:
    """Plot the posterior mean and equal-tailed marginal credible band."""
    x, a = _history(visits, alpha, outcome, truth)
    lower, upper = credible_interval(alpha, level)
    ax = chart(
        ax,
        f"Probability of outcome {outcome}",
        "Observations",
        "Transition probability",
    )
    ax.fill_between(
        x,
        array(lower[:, outcome]),
        array(upper[:, outcome]),
        color=TEAL,
        alpha=0.2,
        label=f"{level:.0%} credible interval",
    )
    ax.plot(x, a[:, outcome] / a.sum(axis=1), color=TEAL, lw=2, label="Posterior mean")
    if truth is not None:
        ax.axhline(truth, color=INK, ls="--", label="True probability")
    visits_axis(ax)
    ax.set_ylim(0, 1)
    ax.legend(frameon=False)
    return ax


def plot_visits_uncertainty_error(
    visits: Tensor,
    epistemic: Tensor,
    error: Tensor,
    *,
    error_label: str = "Total variation distance",
    ax: Axes | None = None,
) -> Axes:
    """Draw one point per supplied state-action pair, including zero visits."""
    if visits.shape != epistemic.shape or visits.shape != error.shape:
        raise ValueError("Visits, uncertainty and error must have identical shapes.")
    x, y, z = (array(v).ravel() for v in (visits, epistemic, error))
    if (x < 0).any():
        raise ValueError("Visits must be non-negative.")
    ax = chart(
        ax,
        "Evidence and transition error",
        "State-action visits",
        "Epistemic uncertainty (nats)",
    )
    dots = ax.scatter(x, y, c=z, cmap="viridis", s=58, edgecolor="white", linewidth=0.6)
    ax.figure.colorbar(dots, ax=ax, label=error_label)
    visits_axis(ax)
    return ax
