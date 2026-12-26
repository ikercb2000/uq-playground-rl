# import packages
import torch
from torch.distributions import Dirichlet

# import modules
from uqrl.core import Tensor

# posterior Dirichlet distribution
def posterior(alpha: Tensor) -> Dirichlet:
    """Interpret the last axis as outcomes and preserve all leading axes."""
    if not alpha.is_floating_point():
        raise TypeError("Dirichlet concentrations must be floating-point tensors.")
    if alpha.ndim == 0 or alpha.size(-1) == 0:
        raise ValueError("Expected a non-empty outcome axis.")
    if not (alpha > 0).all() or not torch.isfinite(alpha.sum(dim=-1)).all():
        raise ValueError("Concentrations must be positive with finite totals.")
    return Dirichlet(alpha, validate_args=False)
