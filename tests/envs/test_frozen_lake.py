"""Check FrozenLake transitions, batch semantics and renderings."""

import numpy as np
import pytest
import torch

from uqrl.envs import FrozenLakeEnv


def test_safe_route_and_absorbing_goal():
    env = FrozenLakeEnv(is_slippery=False)
    current = env.reset()
    assert current["state"].item() == 0
    for action, expected in zip((2, 2, 1, 1, 1, 2), (1, 2, 6, 10, 14, 15), strict=True):
        current["action"] = torch.tensor(action)
        successor = env.step(current)["next"]
        assert env.state_spec.is_in(successor)
        assert env.observation_spec.is_in(successor)
        assert successor["state"] == successor["observation"] == expected
        assert successor["reward"] == float(expected == 15)
        assert successor["done"] == successor["terminated"] == (expected == 15)
        assert not successor["truncated"]
        current = successor.exclude("reward")
    final = env.rand_step(current)["next"]
    assert final["state"] == 15
    assert final["step_count"] == 6
    assert final["reward"] == 0


def test_batched_hole_goal_and_timeout():
    env = FrozenLakeEnv(
        ("FHF", "FSG"), is_slippery=False, batch_size=(2, 2), max_steps=1
    )
    data = env.reset()
    data["action"] = torch.tensor([[0, 1], [2, 3]])
    result = env.step(data)["next"]
    assert result["state"].tolist() == [[3, 4], [5, 1]]
    assert result["terminated"].tolist() == [[False, False], [True, True]]
    assert result["truncated"].tolist() == [[True, True], [False, False]]
    assert result["reward"].tolist() == [[0, 0], [1, 0]]
    assert result["done"].all()


def test_time_axis_and_frozen_entries():
    env = FrozenLakeEnv(is_slippery=False, batch_size=(2,), max_steps=3)

    def left(data):
        return data.set("action", torch.zeros(2, dtype=torch.long))

    batch = env.rollout(5, left)
    assert batch.batch_size == (2, 3)
    assert batch["next", "step_count"][0].tolist() == [1, 2, 3]
    assert not batch["next", "state"].any()
    assert batch["next", "truncated"][:, -1].all()
    extended = env.rollout(5, left, break_when_any_done=False)
    assert extended["next", "step_count"][0].tolist() == [1, 2, 3, 3, 3]


def test_reproducible_slips_have_three_possible_directions():
    env = FrozenLakeEnv(("FFF", "FSF", "FFG"), batch_size=(3000,), max_steps=None)
    data = env.reset().set("action", torch.full((3000,), 2))
    env.set_seed(42)
    first = env.step(data)["next", "state"]
    env.set_seed(42)
    second = env.step(data)["next", "state"]
    assert torch.equal(first, second)
    states, counts = first.unique(return_counts=True)
    assert states.tolist() == [1, 5, 7]
    assert (counts - 1000).abs().max() < 150


@pytest.mark.parametrize("desc", [(), ("S", "FG"), ("SXG",), ("SSG",), ("SF",)])
def test_invalid_maps(desc):
    with pytest.raises(ValueError):
        FrozenLakeEnv(desc)


@pytest.mark.parametrize(
    "action", [torch.tensor(-1), torch.tensor(4), torch.tensor(1.0)]
)
def test_invalid_action(action):
    env = FrozenLakeEnv()
    with pytest.raises(ValueError, match="action"):
        env.step(env.reset().set("action", action))


def test_render_specific_frames():
    env = FrozenLakeEnv(("SHG",), is_slippery=False)
    data = env.reset().set("action", torch.tensor(2))
    successor = env.step(data)["next"]
    assert "[S]" in env.render(data, "ansi")
    assert "[H]" in env.render(successor, "ansi")
    image = env.render(data)
    rgb = env.render(data, "rgb_array")
    assert rgb.dtype == np.uint8
    assert rgb.shape == (image.height, image.width, 3)
    assert np.array_equal(np.asarray(image), rgb)
    assert not np.array_equal(rgb, env.render(successor, "rgb_array"))
    with pytest.raises(ValueError, match="scalar"):
        env.render(torch.stack([data, data]))
