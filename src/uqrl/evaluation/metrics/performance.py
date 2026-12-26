# import packages
import torch

# import modules
from uqrl.core import Tensor, TensorTree

# value getter auxiliary function with checks
def _values(results: TensorTree, key: str) -> Tensor:
    if not results.batch_size or results.batch_size[-1] == 0:
        raise ValueError("Expected a non-empty episode axis from evaluate().")
    values = results[key]
    if values.shape != results.batch_size:
        raise ValueError(f"Expected one scalar per episode for {key}.")
    return values

# mean computer auxiliary function with checks
def _mean(values: Tensor) -> Tensor:
    if not values.is_floating_point():
        values = values.to(torch.get_default_dtype())
    return values.mean(dim=-1)

# mean return function
def mean_return(results: TensorTree) -> Tensor:
    """Return the mean undiscounted return across episodes."""
    return _mean(_values(results, "episode_return"))

# std deviation of returns function
def std_return(results: TensorTree, *, correction: int = 1) -> Tensor:
    """Compute return standard deviation with divisor N - correction. Use 1
    for the sample standard deviation or 0 for the population value.
    """
    returns = _values(results, "episode_return")
    if correction not in (0, 1) or returns.size(-1) <= correction:
        raise ValueError("Use correction=0 or 1 and more episodes than the correction.")
    if not returns.is_floating_point():
        returns = returns.to(torch.get_default_dtype())
    return returns.std(dim=-1, correction=correction)

# mean episode length function
def mean_episode_length(results: TensorTree) -> Tensor:
    """Return the average number of executed steps per episode."""
    return _mean(_values(results, "episode_length"))

# success rate given threshold function
def success_rate(results: TensorTree, *, threshold: float = 1.0) -> Tensor:
    """Estimate P(return >= threshold). The default matches FrozenLake's goal."""
    return _mean(_values(results, "episode_return") >= threshold)

# truncation rate function
def truncation_rate(results: TensorTree) -> Tensor:
    """Return the fraction truncated by the environment."""
    return _mean(_values(results, "truncated"))

# cutoff rate function
def cutoff_rate(results: TensorTree) -> Tensor:
    """Return the fraction stopped by the evaluator's step limit."""
    return _mean(_values(results, "cutoff"))
