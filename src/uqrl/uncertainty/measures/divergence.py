"""Distances and divergences between categorical probability vectors."""

import torch

from uqrl.core import Tensor


def _check_probabilities(p: Tensor, q: Tensor) -> None:
    for name, values in (("p", p), ("q", q)):
        if not values.is_floating_point():
            raise TypeError(f"{name} must be a floating-point tensor.")
        if values.ndim == 0 or values.size(-1) == 0:
            raise ValueError(f"{name} must have a non-empty outcome axis.")
        if not ((values >= 0) & (values <= 1)).all():
            raise ValueError(f"{name} must contain probabilities in [0, 1].")
        totals = values.sum(dim=-1)
        if not torch.allclose(totals, torch.ones_like(totals)):
            raise ValueError(f"{name} must sum to one along the last axis.")
    if p.size(-1) != q.size(-1) or p.device != q.device:
        raise ValueError("Distributions must share the outcome count and device.")


def total_variation_distance(p: Tensor, q: Tensor) -> Tensor:
    """Return half the L1 distance over outcomes, broadcasting batch axes."""
    _check_probabilities(p, q)
    return (p - q).abs().sum(dim=-1) / 2


def kl_divergence(p: Tensor, q: Tensor) -> Tensor:
    """Compute D_KL(p || q) in nats, reducing the last (outcome) axis.

    Use p for the true distribution and q for the estimate. A positive
    probability under p with zero mass under q gives infinite divergence.
    """
    _check_probabilities(p, q)
    dtype = torch.promote_types(p.dtype, q.dtype)
    p, q = p.to(dtype), q.to(dtype)
    # xlogy gives zero for p = 0, even when q is also zero.
    terms = torch.xlogy(p, p) - torch.xlogy(p, q)
    return terms.sum(dim=-1).clamp_min(0)
