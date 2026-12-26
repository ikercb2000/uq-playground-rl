"""Check analytic Dirichlet metrics against known categorical examples."""

import math

import pytest
import torch

from uqrl.uncertainty.decomposition import entropy_decomposition
from uqrl.uncertainty.measures import (
    expected_entropy,
    mutual_information,
    posterior_variance,
    predictive_entropy,
)


def test_uniform_binary_posterior():
    # A uniform probability on [0, 1] has variance 1/12 and mean entropy 1/2.
    alpha = torch.ones(2, dtype=torch.float64)
    assert predictive_entropy(alpha).item() == pytest.approx(math.log(2))
    assert expected_entropy(alpha).item() == pytest.approx(0.5)
    assert mutual_information(alpha).item() == pytest.approx(math.log(2) - 0.5)
    torch.testing.assert_close(
        posterior_variance(alpha), torch.full_like(alpha, 1 / 12)
    )


def test_more_evidence_with_same_mean_reduces_epistemic_uncertainty():
    alpha = torch.tensor([[1.0, 2.0], [100.0, 200.0]], dtype=torch.float64)
    parts = entropy_decomposition(alpha)
    torch.testing.assert_close(parts["total"][0], parts["total"][1])
    assert parts["epistemic"][0] > parts["epistemic"][1] > 0
    assert parts["aleatoric"][0] < parts["aleatoric"][1]
    assert (posterior_variance(alpha)[0] > posterior_variance(alpha)[1]).all()


def test_frozen_lake_shape_and_decomposition():
    alpha = torch.ones(16, 4, 16, dtype=torch.float64)
    alpha[0, 2, 1] += 5
    parts = entropy_decomposition(alpha)
    assert parts.batch_size == (16, 4)
    assert parts.device == alpha.device
    assert posterior_variance(alpha).shape == alpha.shape
    torch.testing.assert_close(parts["total"], parts["aleatoric"] + parts["epistemic"])
    torch.testing.assert_close(parts["epistemic"], mutual_information(alpha))
    assert parts["total"][0, 2] < parts["total"][0, 1]


@pytest.mark.parametrize("bad", [[], [0.0, 1.0], [-1.0, 1.0], [math.inf], [math.nan]])
def test_invalid_concentrations(bad):
    with pytest.raises(ValueError):
        entropy_decomposition(torch.tensor(bad))
