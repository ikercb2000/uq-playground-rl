"""Plot evaluation metrics without displaying or saving figures implicitly.

Importing this package applies the SciencePlots style to matplotlib.
"""

from ._common import apply_style
from .heatmaps import plot_action_heatmaps, plot_state_heatmap
from .learning_curves import plot_learning_curve
from .sensitivity import plot_paired_differences
from .uncertainty import (
    plot_credible_interval,
    plot_posterior_distributions,
    plot_uncertainty_curves,
    plot_visits_uncertainty_error,
)

apply_style()

__all__ = [
    "apply_style",
    "plot_action_heatmaps",
    "plot_credible_interval",
    "plot_learning_curve",
    "plot_paired_differences",
    "plot_posterior_distributions",
    "plot_state_heatmap",
    "plot_uncertainty_curves",
    "plot_visits_uncertainty_error",
]
