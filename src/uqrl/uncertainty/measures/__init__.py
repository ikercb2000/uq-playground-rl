"""Measures for Dirichlet posteriors over categorical probabilities."""

from .entropy import expected_entropy, predictive_entropy
from .mutual_information import mutual_information
from .variance import posterior_variance

__all__ = [
    "expected_entropy",
    "mutual_information",
    "posterior_variance",
    "predictive_entropy",
]
