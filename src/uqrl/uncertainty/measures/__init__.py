"""Measures for categorical distributions and their Dirichlet posteriors."""

from .divergence import kl_divergence, total_variation_distance
from .entropy import expected_entropy, predictive_entropy
from .intervals import credible_interval, credible_interval_width
from .mutual_information import mutual_information
from .variance import posterior_variance

__all__ = [
    "credible_interval",
    "credible_interval_width",
    "expected_entropy",
    "kl_divergence",
    "mutual_information",
    "posterior_variance",
    "predictive_entropy",
    "total_variation_distance",
]
