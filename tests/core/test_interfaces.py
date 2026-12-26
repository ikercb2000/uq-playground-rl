"""Contract tests with minimal deterministic doubles."""

import inspect

import pytest
import torch
from tensordict import TensorDict
from tensordict.nn import TensorDictModuleBase, TensorDictSequential

from uqrl import core
from uqrl.core import (
    AlgorithmBase,
    CollectorBase,
    CompositeSpec,
    EnvBase,
    ModuleBase,
    PolicyBase,
    ProbabilisticPolicyBase,
    TensorSpec,
    UncertaintyBase,
)


class DummyEnv(EnvBase):
    def __init__(self, batch_size=(), **kwargs):
        super().__init__(
            batch_size=batch_size,
            observation_spec=TensorSpec(),
            state_spec=TensorSpec(dtype=torch.long),
            action_spec=TensorSpec(dtype=torch.long, space=(0, 3)),
            **kwargs,
        )

    def _reset(self, tensordict):
        data = self.state_spec.zero(self.batch_size)
        return data.set("observation", data["state"].float() + 10)

    def _step(self, tensordict):
        state = tensordict["state"] + 1
        return TensorDict(
            {
                "observation": state.float() + 10,
                "state": state,
                "reward": state.float(),
                "truncated": state == 2,
            },
            batch_size=self.batch_size,
        )

    def _set_seed(self, seed):
        self.seed = seed


class DummyPolicy(ProbabilisticPolicyBase):
    def get_distribution(self, tensordict):
        return torch.distributions.Categorical(
            logits=torch.zeros(*tensordict.batch_size, 4)
        )

    def forward(self, tensordict):
        return tensordict.set(self.action_key, self.get_distribution(tensordict).mode)


class DummyEstimator(UncertaintyBase):
    def forward(self, tensordict):
        return tensordict.set(
            self.out_keys[0], tensordict[self.in_keys[0]] * self.weight
        )


class DummyAlgorithm(AlgorithmBase):
    def _update(self, batch):
        return batch.select(*self.in_keys)


class DummyCollector(CollectorBase):
    def _collect(self, max_frames):
        return self.env.rollout(max_frames, self.policy)


def test_exports_and_abstract_contracts():
    assert all(getattr(core, name) is not None for name in core.__all__)
    for cls in (
        ModuleBase,
        EnvBase,
        PolicyBase,
        ProbabilisticPolicyBase,
        UncertaintyBase,
        AlgorithmBase,
        CollectorBase,
    ):
        assert inspect.isabstract(cls)
    assert issubclass(ModuleBase, TensorDictModuleBase)


@pytest.mark.parametrize(
    "dtype, bounds",
    [(torch.float32, (-2, 2)), (torch.long, (0, 4)), (torch.bool, (0, 1))],
)
def test_tensor_spaces(dtype, bounds):
    spec = TensorSpec((1,), dtype=dtype, space=bounds)
    assert spec.is_in(spec.rand((2, 3)))
    assert not spec.is_in(torch.zeros(2, 2, dtype=dtype))
    projected = spec.project(torch.tensor([[-5.0], [8.0]]))
    assert spec.is_in(projected)
    assert projected.flatten().tolist() == list(bounds)
    assert spec.expand(3, 5).zero().shape == (3, 5)
    assert spec.shape == (1,)
    assert spec.to("meta").zero().device.type == "meta"


def test_nested_spaces():
    spec = CompositeSpec(
        {"red": CompositeSpec({"action": TensorSpec((2,))}, shape=(3,))}
    )
    spec.set(("blue", "sensor", "x"), TensorSpec(space=(-1, 1)))
    data = spec.expand(2, 4).rand()
    assert data["red"].batch_size == (2, 4, 3)
    assert data["red", "action"].shape == (2, 4, 3, 2)
    assert spec.keys(True, True) == [("red", "action"), ("blue", "sensor", "x")]
    assert spec.is_in(data)
    data["blue", "sensor", "x"].fill_(8)
    assert not spec.is_in(data)
    assert spec.is_in(spec.project(data))
    assert not spec.is_in(data)
    assert spec.clone()["red"] is not spec["red"]
    assert spec.get("missing") is None
    with pytest.raises(KeyError):
        spec.set(("red", "action", "invalid"), TensorSpec())


@pytest.mark.parametrize("batch", [(), (2,), (2, 3)])
def test_rollout(batch):
    env = DummyEnv(batch)
    assert env.input_spec["state"] is env.state_spec
    assert env.output_spec["observation"] is env.observation_spec
    assert env.action_keys == ["action"]
    assert env.reward_keys == ["reward"]
    assert env.observation_keys == ["observation"]
    env.set_seed(31)
    actions = env.rand_action()
    env.set_seed(31)
    assert env.seed == 31
    assert torch.equal(actions["action"], env.rand_action()["action"])
    result = env.rollout(5)
    assert result.batch_size == (*batch, 2)
    assert (result["observation"] == result["state"] + 10).all()
    assert (result["next", "state"] == result["state"] + 1).all()
    assert not result["next", "terminated"].any()
    assert result["next", "truncated"][..., 1].all()
    assert torch.equal(result["next", "done"], result["next", "truncated"])
    assert "reward" not in result
    assert "action" not in result["next"]
    assert env.to("cpu") is env
    with pytest.raises(KeyError):
        env.step(env.reset())
    env.close()
    with pytest.raises(RuntimeError):
        env.rand_step()


def test_group_scoped_flags_and_actions():
    flags = CompositeSpec()
    actions = CompositeSpec()
    for name, count in (("red", 2), ("blue", 3)):
        flags.set(
            name,
            CompositeSpec(
                {
                    k: TensorSpec(dtype=torch.bool)
                    for k in ("done", "terminated", "truncated")
                },
                shape=(count,),
            ),
        )
        actions.set(name, CompositeSpec({"action": TensorSpec()}, shape=(count,)))

    class GroupEnv(DummyEnv):
        def _step(self, tensordict):
            data = self.done_spec.zero(self.batch_size)
            del data["red", "done"]
            data["red", "terminated"][:, 0] = True
            return data.set("reward", torch.zeros(self.batch_size))

    env = GroupEnv((4,), done_spec=flags)
    env.action_spec = actions
    data = env.rand_action(env.reset())
    assert actions.is_in(data) and flags.is_in(data)
    assert len(env.action_keys) == 2
    assert data["blue"].batch_size == (4, 3)
    successor = env.step(data)["next"]
    assert successor["red", "done"].shape == (4, 2)
    assert successor["red", "done"][:, 0].all()
    assert not successor["red", "done"][:, 1].any()
    assert not successor["blue", "done"].any()


def test_composition_and_gradients():
    policy = DummyPolicy(
        ["observation"], TensorSpec(dtype=torch.long), ("red", "action")
    )
    estimator = DummyEstimator(
        ["observation"],
        [("uq", "score")],
        target="return",
        uncertainty_type="epistemic",
        method="dummy",
    )
    estimator.weight = torch.nn.Parameter(torch.tensor(1.0))
    data = TensorDict({"observation": torch.ones(3)}, batch_size=[3])
    output = TensorDictSequential(policy, estimator)(data)
    assert torch.allclose(policy.log_prob(output), -policy.entropy(output))
    output["uq", "score"].sum().backward()
    assert estimator.weight.grad == 3
    assert "weight" in estimator.state_dict()
    estimator.reset()
    with pytest.raises(NotImplementedError):
        estimator.sample(output)
    with pytest.raises(NotImplementedError):
        estimator.update(output)


def test_collection_and_checkpoint():
    env = DummyEnv()
    policy = DummyPolicy(["observation"], env.action_spec)
    collector = DummyCollector(env, policy, frames_per_batch=2, total_frames=5)
    assert collector.set_seed(12) == env.seed
    batches = list(collector)
    assert [b.numel() for b in batches] == [2, 2, 1]
    assert collector.frames_collected == 5
    learner = DummyAlgorithm([("next", "reward")])
    with pytest.raises(KeyError):
        learner.update(env.reset())
    assert learner.update(batches[0])["next", "reward"].tolist() == [1, 2]
    restored = DummyAlgorithm(learner.in_keys)
    restored.load_state_dict(learner.state_dict())
    assert restored.update_count == 1
    collector.reset()
    assert collector.frames_collected == 0
    collector.shutdown()
    assert env.is_closed
    with pytest.raises(StopIteration):
        next(collector)


def test_collector_can_continue_an_unfinished_episode():
    class ContinuingCollector(CollectorBase):
        current = None

        def _collect(self, max_frames):
            batch = self.env.rollout(max_frames, tensordict=self.current)
            self.current = batch[-1]["next"].exclude("reward")
            return batch

    collector = ContinuingCollector(DummyEnv(), frames_per_batch=1, total_frames=2)
    first, second = collector
    assert torch.equal(first["next", "state"], second["state"])
    assert second["next", "truncated"].all()


def test_invalid_inputs():
    with pytest.raises(ValueError):
        TensorSpec(space=(2, 1))
    with pytest.raises(ValueError):
        DummyEnv((2,)).rand_step(TensorDict({}, batch_size=[3]))
    with pytest.raises(ValueError):
        DummyCollector(DummyEnv(), frames_per_batch=0)


def test_inconsistent_termination_is_rejected():
    class InvalidEnv(DummyEnv):
        def _step(self, tensordict):
            return TensorDict(
                {"done": True, "terminated": False, "truncated": False}, []
            )

    with pytest.raises(ValueError, match="terminated OR truncated"):
        InvalidEnv().rand_step()
