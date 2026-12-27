"""Analytic checks for categorical and Dirichlet transition metrics."""

import math

import pytest
import torch

from uqrl.uncertainty.decomposition import variance_decomposition
from uqrl.uncertainty.measures import (
    credible_interval,
    credible_interval_width,
    kl_divergence,
    posterior_variance,
    total_variation_distance,
)


def test_uniform_binary_marginal():
    alpha = torch.ones(2, dtype=torch.float64)
    lower, upper = credible_interval(alpha)
    torch.testing.assert_close(lower, torch.full_like(alpha, 0.025))
    torch.testing.assert_close(upper, torch.full_like(alpha, 0.975))
    torch.testing.assert_close(
        credible_interval_width(alpha, 0.8), torch.full_like(alpha, 0.8)
    )


def test_asymmetric_marginals_and_concentration():
    alpha = torch.tensor([[2.0, 1.0], [200.0, 100.0]])
    lower, upper = credible_interval(alpha, level=0.9)
    # The Beta(2, 1) CDF is x squared.
    assert lower[0, 0].item() == pytest.approx(math.sqrt(0.05))
    assert upper[0, 0].item() == pytest.approx(math.sqrt(0.95))
    torch.testing.assert_close(lower[:, 0], 1 - upper[:, 1])
    widths = credible_interval_width(alpha, level=0.9)
    assert (widths[1] < widths[0]).all()


def test_dominant_concentration_keeps_other_beta_parameter_positive():
    alpha = torch.tensor([1.0, 1e17, 1.0], dtype=torch.float64)
    lower, upper = credible_interval(alpha)
    assert torch.isfinite(lower).all() and torch.isfinite(upper).all()


def test_single_outcome_is_certain():
    alpha = torch.full((3, 1), 0.5)
    lower, upper = credible_interval(alpha)
    assert (lower == 1).all() and (upper == 1).all()
    assert (credible_interval_width(alpha) == 0).all()
    assert (variance_decomposition(alpha)["total"] == 0).all()


@pytest.mark.parametrize("level", [0, 1, -0.5, 1.2, math.nan])
def test_invalid_level(level):
    with pytest.raises(ValueError, match="level"):
        credible_interval(torch.ones(2), level)


def test_indicator_variance_for_uniform_binary_posterior():
    parts = variance_decomposition(torch.ones(2))
    torch.testing.assert_close(parts["total"], torch.full((2,), 1 / 4))
    torch.testing.assert_close(parts["aleatoric"], torch.full((2,), 1 / 6))
    torch.testing.assert_close(parts["epistemic"], torch.full((2,), 1 / 12))


def test_frozen_lake_shapes():
    alpha = torch.ones(16, 4, 16, dtype=torch.float64)
    alpha[0, 0, 4] += 5
    parts = variance_decomposition(alpha)
    assert parts.batch_size == (16, 4)
    torch.testing.assert_close(parts["epistemic"], posterior_variance(alpha))
    torch.testing.assert_close(parts["total"], parts["epistemic"] + parts["aleatoric"])
    for bound in credible_interval(alpha):
        assert bound.shape == alpha.shape
        assert bound.dtype == alpha.dtype and bound.device == alpha.device
    q = alpha / alpha.sum(-1, keepdim=True)
    for measure in (kl_divergence, total_variation_distance):
        torch.testing.assert_close(measure(q, q), torch.zeros_like(q[..., 0]))


def test_support_and_kl_direction():
    p = torch.tensor([1.0, 0.0, 0.0])
    q = torch.tensor([[0.5, 0.5, 0.0], [0.0, 1.0, 0.0]])
    tv = total_variation_distance(p, q)
    torch.testing.assert_close(tv, torch.tensor([0.5, 1.0]))
    torch.testing.assert_close(tv, total_variation_distance(q, p))
    torch.testing.assert_close(
        kl_divergence(p, q), torch.tensor([math.log(2), math.inf])
    )
    assert torch.isposinf(kl_divergence(q, p)).all()


@pytest.mark.parametrize("bad", [[1.0, 1.0], [-0.1, 1.1], [1.0, math.nan], [1.0]])
def test_invalid_probability_vectors(bad):
    for measure in (kl_divergence, total_variation_distance):
        with pytest.raises(ValueError):
            measure(torch.tensor(bad), torch.tensor([0.5, 0.5]))
