"""Equal-tailed marginal credible intervals for Dirichlet probabilities."""

import torch

from uqrl.core import Tensor

from ._dirichlet import posterior


def credible_interval(alpha: Tensor, level: float = 0.95) -> tuple[Tensor, Tensor]:
    """Return lower and upper posterior quantiles for each probability.

    Parameters
    ----------
    alpha : Tensor
        Positive Dirichlet concentrations with outcomes on the last axis.
    level : float, optional
        Marginal posterior mass, strictly between zero and one.

    Returns
    -------
    tuple of Tensor
        Bounds matching alpha in shape, dtype and device. Coverage is marginal,
        not simultaneous across outcomes. SciPy computes quantiles on the CPU
        outside the autograd graph.
    """
    from scipy.special import betaincinv

    if not 0 < level < 1:
        raise ValueError("level must lie strictly between 0 and 1.")
    posterior(alpha)
    if alpha.size(-1) == 1:
        return torch.ones_like(alpha), torch.ones_like(alpha)

    # Each p_i follows Beta(alpha_i, sum of all other concentrations).
    a = alpha.detach().to(device="cpu", dtype=torch.float64)
    # Sum on both sides to avoid subtracting a dominant count from the total.
    b = torch.zeros_like(a)
    b[..., 1:] = a[..., :-1].cumsum(-1)
    b[..., :-1] += a[..., 1:].flip(-1).cumsum(-1).flip(-1)
    tail = (1 - level) / 2
    lower = betaincinv(a.numpy(), b.numpy(), tail)
    upper = betaincinv(a.numpy(), b.numpy(), 1 - tail)
    return torch.from_numpy(lower).to(alpha), torch.from_numpy(upper).to(alpha)


def credible_interval_width(alpha: Tensor, level: float = 0.95) -> Tensor:
    """Return the width of each marginal equal-tailed credible interval."""
    lower, upper = credible_interval(alpha, level)
    return upper - lower
