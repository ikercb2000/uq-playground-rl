"""Plot evaluation metrics without displaying or saving figures implicitly.

Importing this package applies the SciencePlots style to matplotlib.
"""

from ._common import COMPARISON_COLORS, apply_style
from .epistemic import (
    POLICY_COLORS,
    plot_coverage_error,
    plot_epsilon_averaged,
    plot_success_differences,
)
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
    "COMPARISON_COLORS",
    "POLICY_COLORS",
    "apply_style",
    "plot_action_heatmaps",
    "plot_coverage_error",
    "plot_credible_interval",
    "plot_epsilon_averaged",
    "plot_learning_curve",
    "plot_paired_differences",
    "plot_posterior_distributions",
    "plot_state_heatmap",
    "plot_success_differences",
    "plot_uncertainty_curves",
    "plot_visits_uncertainty_error",
]
