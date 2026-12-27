"""Measure uncertainty about one transition with and without slippery ice."""

import torch

from uqrl.envs import FrozenLakeEnv
from uqrl.uncertainty.decomposition import entropy_decomposition
from uqrl.uncertainty.estimation import DirichletTransitionEstimator
from uqrl.uncertainty.measures import posterior_variance

LEFT = 0
CHECKPOINTS = (0, 10, 100, 1000, 10000)


def experiment(slippery: bool) -> None:
    """Repeat the same action from the start to control the amount of evidence."""
    env = FrozenLakeEnv(is_slippery=slippery, batch_size=(CHECKPOINTS[-1],))
    env.set_seed(42)
    estimator = DirichletTransitionEstimator(n_states=16, n_actions=4, prior=1.0)

    # At the top-left corner, left and up hit walls. Down reaches state 4.
    truth = torch.zeros(16, dtype=estimator.alpha.dtype)
    truth[0], truth[4] = (2 / 3, 1 / 3) if slippery else (1.0, 0.0)

    try:
        starts = env.reset()
        starts["action"] = torch.full(env.batch_size, LEFT, dtype=torch.long)
        transitions = env.step(starts)
        print(
            f"\nSlippery = {slippery} | True P(0) = {truth[0]:.4f}, P(4) = {truth[4]:.4f}"
        )
        print(
            "  Visits    P(0)    P(4)   TV error   SD[p0]    Total  Aleatoric  Epistemic"
        )
        previous = 0
        for visits in CHECKPOINTS:
            # Add only the new observations since the last checkpoint.
            if visits > previous:
                estimator.update(transitions[previous:visits])
            previous = visits

            alpha = estimator.alpha[env.start, LEFT]
            mean = alpha / alpha.sum()
            error = (mean - truth).abs().sum() / 2
            sd = posterior_variance(alpha)[0].sqrt()
            uq = entropy_decomposition(alpha)
            print(
                f"{visits:8d} {mean[0]:7.4f} {mean[4]:7.4f} {error:10.4f}"
                f" {sd:8.5f} {uq['total']:8.4f} {uq['aleatoric']:10.4f}"
                f" {uq['epistemic']:10.6f}"
            )
    finally:
        env.close()


if __name__ == "__main__":
    experiment(slippery=False)
    experiment(slippery=True)
