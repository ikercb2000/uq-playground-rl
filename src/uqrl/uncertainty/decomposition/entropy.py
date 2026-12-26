# import packages
from tensordict import TensorDict

# import modules
from uqrl.core import Tensor, TensorTree
from uqrl.uncertainty.measures import expected_entropy, predictive_entropy

# entropy decomposition function
def entropy_decomposition(alpha: Tensor) -> TensorTree:
    """
    Return categorical uncertainties in nats for each Dirichlet posterior.
    """
    total = predictive_entropy(alpha)
    aleatoric = expected_entropy(alpha)
    return TensorDict(
        {
            "total": total,
            "aleatoric": aleatoric,
            "epistemic": (total - aleatoric).clamp_min(0),
        },
        batch_size=alpha.shape[:-1],
        device=alpha.device,
    )
