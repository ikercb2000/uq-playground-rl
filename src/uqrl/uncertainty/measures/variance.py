# import modules
from uqrl.core import Tensor
from ._dirichlet import posterior

# posterior variance function
def posterior_variance(alpha: Tensor) -> Tensor:
    """Return Var(p_i) = m_i (1 - m_i) / (A + 1) for every outcome.
    """
    mean = posterior(alpha).mean
    return mean * (1 - mean) / (alpha.sum(dim=-1, keepdim=True) + 1)
