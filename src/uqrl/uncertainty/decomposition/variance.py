"""Predictive variance of categorical outcome indicators."""

from tensordict import TensorDict

from uqrl.core import Tensor, TensorTree
from uqrl.uncertainty.measures._dirichlet import posterior


def variance_decomposition(alpha: Tensor) -> TensorTree:
    """Decompose Var(1{next_state = i}) for each possible outcome i.

    For a Dirichlet posterior with total concentration A and mean m_i,
    the predictive variance m_i (1 - m_i) equals the sum of the expected
    conditional variance E[p_i (1 - p_i)] and posterior variance Var(p_i).

    Each field retains the outcome axis. For example, [16, 4, 16] inputs
    yield a TensorDict with batch size [16, 4] and three [16, 4, 16] fields.
    """
    mean = posterior(alpha).mean
    concentration = alpha.sum(dim=-1, keepdim=True)
    total = mean * (1 - mean)
    epistemic = total / (concentration + 1)
    return TensorDict(
        {
            "total": total,
            "aleatoric": epistemic * concentration,
            "epistemic": epistemic,
        },
        batch_size=alpha.shape[:-1],
        device=alpha.device,
    )
