"""Regression tests for the sequential tabular Q-learning update."""

import pytest
import torch
from tensordict import TensorDict

from uqrl.algorithms.model_free.value_based.q_learning import TabularQLearning


def make_learner():
    return TabularQLearning(
        in_keys=[
            "state",
            "action",
            ("next", "state"),
            ("next", "reward"),
            ("next", "terminated"),
        ],
        n_states=16,
        n_actions=4,
        learning_rate=0.1,
        gamma=0.9,
    )


def make_batch(shape, *, terminated=True, truncated=False):
    return TensorDict(
        {
            "state": torch.full(shape, 14),
            "action": torch.full(shape, 2),
            "next": {
                "state": torch.full(shape, 15),
                "reward": torch.ones(shape),
                "terminated": torch.full(shape, terminated),
                "truncated": torch.full(shape, truncated),
            },
        },
        batch_size=shape,
    )


@pytest.mark.parametrize(
    "terminated,truncated,target", [(True, False, 1.0), (False, True, 1.72)]
)
def test_single_transition_target(terminated, truncated, target):
    learner = make_learner()
    learner.q_table[14, 2] = 0.5
    learner.q_table[15, 3] = 0.8
    info = learner.update(make_batch((), terminated=terminated, truncated=truncated))
    assert info.batch_size == ()
    assert info["td_target"].item() == pytest.approx(target)
    assert info["td_error"].item() == pytest.approx(target - 0.5)
    assert info["current_q_value"].item() == pytest.approx(0.5)
    assert learner.q_table[14, 2].item() == pytest.approx(0.5 + 0.1 * (target - 0.5))


def test_repeated_indices_and_metrics_keep_original_batch_shape():
    learner = make_learner()
    learner.q_table[14, 2] = 0.5
    info = learner.update(make_batch((1, 2)))
    assert info.batch_size == (1, 2)
    torch.testing.assert_close(info["current_q_value"], torch.tensor([[0.5, 0.55]]))
    torch.testing.assert_close(info["td_target"], torch.tensor([[1.0, 1.0]]))
    torch.testing.assert_close(info["td_error"], torch.tensor([[0.5, 0.45]]))
    assert learner.q_table[14, 2].item() == pytest.approx(0.595)
    assert learner.update_count == 1


def test_invalid_later_transition_leaves_table_unchanged():
    learner = make_learner()
    batch = make_batch((2,))
    batch["state"][1] = -1
    with pytest.raises(ValueError, match="state must be in"):
        learner.update(batch)
    assert not learner.q_table.any()
    assert learner.update_count == 0


def test_empty_batch_is_rejected():
    learner = make_learner()
    with pytest.raises(ValueError, match="at least one transition"):
        learner.update(make_batch((0,)))
    assert learner.update_count == 0


def test_checkpoint_preserves_snapshot_and_shared_table(tmp_path):
    learner = make_learner()
    learner.update(make_batch(()))
    snapshot = learner.state_dict()
    learner.update(make_batch(()))
    assert snapshot["q_table"][14, 2].item() == pytest.approx(0.1)

    path = tmp_path / "checkpoint.pt"
    torch.save(snapshot, path)
    restored = make_learner()
    shared_table = restored.q_table
    restored.load_state_dict(torch.load(path, weights_only=True))
    assert restored.q_table is shared_table
    assert restored.update_count == 1
    torch.testing.assert_close(shared_table, snapshot["q_table"])
    restored.update(make_batch(()))
    torch.testing.assert_close(shared_table, learner.q_table)


@pytest.mark.parametrize(
    "key, value, error",
    [
        ("update_count", -1, ValueError),
        ("update_count", True, ValueError),
        ("q_table", None, TypeError),
        ("q_table", torch.zeros(1, 4), ValueError),
        ("q_table", torch.full((16, 4), float("nan")), ValueError),
        ("q_table", torch.full((16, 4), 1e100, dtype=torch.float64), ValueError),
    ],
)
def test_invalid_checkpoint_preserves_learning(key, value, error):
    learner = make_learner()
    learner.update(make_batch(()))
    before = learner.q_table.clone()
    checkpoint = {"update_count": 8, "q_table": torch.zeros_like(before)}
    checkpoint[key] = value
    with pytest.raises(error, match=key):
        learner.load_state_dict(checkpoint)
    torch.testing.assert_close(learner.q_table, before)
    assert learner.update_count == 1


@pytest.mark.parametrize("key", ["q_table", "update_count"])
def test_missing_checkpoint_key(key):
    learner = make_learner()
    checkpoint = learner.state_dict()
    del checkpoint[key]
    with pytest.raises(KeyError, match=key):
        learner.load_state_dict(checkpoint)
