# import packages
import torch

# import modules
from uqrl.core import Tensor
from ._dirichlet import posterior

# predictive entropy function
def predictive_entropy(alpha: Tensor) -> Tensor:
    """Compute H(E[p]) for p ~ Dirichlet(alpha), reducing the outcome axis."""
    probabilities = posterior(alpha).mean
    return -torch.xlogy(probabilities, probabilities).sum(dim=-1)

# expected entropy function
def expected_entropy(alpha: Tensor) -> Tensor:
    """
    Compute the posterior expectation of categorical entropy in nats.
    """
    probabilities = posterior(alpha).mean
    total = alpha.sum(dim=-1, keepdim=True)
    # Subtract before averaging to avoid cancellation across outcomes.
    terms = torch.digamma(total + 1) - torch.digamma(alpha + 1)
    return (probabilities * terms).sum(dim=-1)
