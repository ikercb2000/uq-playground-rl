"""Check Bayesian updates, queries and sampling from transition posteriors."""

import pytest
import torch
from tensordict import TensorDict

from uqrl.collectors.step import StepCollector
from uqrl.envs import FrozenLakeEnv
from uqrl.policies.epsilon_greedy import EpsilonGreedyPolicy
from uqrl.uncertainty.decomposition import entropy_decomposition
from uqrl.uncertainty.estimation import DirichletTransitionEstimator


def transition():
    return TensorDict({"state": 0, "action": 1, "next": {"state": 2}}, batch_size=[])


def test_counts_repeated_transitions_across_batch_axes():
    estimator = DirichletTransitionEstimator(3, 2, prior=0.5)
    batch = transition().expand(2, 3).clone()
    batch["next", "state"][1, 0] = 0
    estimator.update(batch)
    expected = torch.full_like(estimator.alpha, 0.5)
    expected[0, 1, 2] += 5
    expected[0, 1, 0] += 1
    torch.testing.assert_close(estimator.alpha, expected)
    query = batch.exclude("next")
    assert estimator(query)["uncertainty", "alpha"].shape == (2, 3, 3)


def test_scalar_query_is_a_snapshot_and_checkpoint_restores_prior():
    estimator = DirichletTransitionEstimator(3, 2, prior=0.5)
    data = transition()
    snapshot = estimator(data)["uncertainty", "alpha"]
    estimator.update(data)
    assert snapshot.tolist() == [0.5, 0.5, 0.5]
    assert estimator(data)["uncertainty", "alpha"].tolist() == [0.5, 0.5, 1.5]
    restored = DirichletTransitionEstimator(3, 2)
    restored.load_state_dict(estimator.state_dict())
    torch.testing.assert_close(restored.alpha, estimator.alpha)
    restored.reset()
    assert restored.prior == 0.5
    assert (restored.alpha == 0.5).all()
    assert not list(restored.parameters())


@pytest.mark.parametrize("shape", [(), (5,), (4, 5)])
def test_sampling_preserves_batch_and_probability_axes(shape):
    estimator = DirichletTransitionEstimator(3, 2)
    data = transition().expand(2, 3).clone()
    samples = estimator.sample(data, shape)["uncertainty", "samples"]
    assert samples.shape == (2, 3, *shape, 3)
    assert (samples >= 0).all()
    torch.testing.assert_close(samples.sum(-1), torch.ones_like(samples[..., 0]))
    assert (estimator.alpha == 1).all()


def test_nested_keys_and_invalid_batch_do_not_partially_update():
    estimator = DirichletTransitionEstimator(
        3,
        2,
        state_key=("team", "s"),
        action_key=("team", "a"),
        next_state_key=("next", "team", "s"),
        alpha_key="params",
    )
    batch = TensorDict(
        {"team": {"s": [0, 1], "a": [1, 0]}, "next": {"team": {"s": [2, -1]}}},
        batch_size=[2],
    )
    with pytest.raises(IndexError):
        estimator.update(batch)
    assert (estimator.alpha == 1).all()
    batch["next", "team", "s"][1] = 0
    estimator.update(batch)
    assert estimator(batch)["params"].tolist() == [[1, 1, 2], [2, 1, 1]]


def test_collector_includes_transitions_to_the_goal():
    env = FrozenLakeEnv(desc=("SG",), is_slippery=False)
    table = torch.zeros(2, 4)
    table[:, 2] = 1
    policy = EpsilonGreedyPolicy(table, env.action_spec, epsilon=0)
    collector = StepCollector(env, policy, frames_per_batch=4)
    estimator = DirichletTransitionEstimator(2, 4)
    before = entropy_decomposition(estimator.alpha)["epistemic"]
    estimator.update(collector.collect())
    after = entropy_decomposition(estimator.alpha)["epistemic"]
    assert estimator.alpha[0, 2].tolist() == [1, 5]
    assert after[0, 2] < before[0, 2]
    assert after[0, 0] == before[0, 0]


@pytest.mark.parametrize("prior", [0, -1, float("inf"), float("nan")])
def test_invalid_prior(prior):
    with pytest.raises(ValueError, match="prior"):
        DirichletTransitionEstimator(3, 2, prior=prior)
