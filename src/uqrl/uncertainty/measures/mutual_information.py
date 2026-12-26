# import modules
from uqrl.core import Tensor
from .entropy import expected_entropy, predictive_entropy

# mutual information function
def mutual_information(alpha: Tensor) -> Tensor:
    """Return I(outcome; p) = H(E[p]) - E[H(p)] in nats for Dirichlet p."""
    # Round-off can make a theoretically zero difference slightly negative.
    return (predictive_entropy(alpha) - expected_entropy(alpha)).clamp_min(0)
