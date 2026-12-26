# import packages

import torch
from tensordict import TensorDict

# import modules

from uqrl.core import AlgorithmBase, TensorTree, NestedKey, Device
from typing import Any, Mapping, Sequence

# tabular Q learning from AlgorithmBase

class TabularQLearning(AlgorithmBase):

    def __init__(
        self,
        in_keys: Sequence[NestedKey],
        n_states: int,
        n_actions: int,
        learning_rate: float,
        gamma: float,
        device: Device = "cpu",
    ) -> None:
        super().__init__(in_keys=in_keys,device=device) # initialise algorithm
        if (not n_states > 0) or ((not isinstance(n_states,int)) and (not isinstance(n_states, bool))):
            raise ValueError("n_states must be positive.")
        if (not n_actions > 0) or ((not isinstance(n_actions,int)) and (not isinstance(n_states, bool))):
            raise ValueError("n_actions must be positive.")
        if (learning_rate <= 0) or (learning_rate>1):
            raise ValueError("learning_rate must be >0 and <=1.")
        if (gamma < 0) or (gamma>1):
            raise ValueError("gamma must be >=0 and <=1.")
        self.n_states = n_states
        self.n_actions = n_actions
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.q_table = torch.zeros( # Q-table (zeros, empty)
            (n_states,n_actions),
            dtype=torch.float32,
            device=self.device
            )

    @torch.no_grad()
    def _update(self, batch: TensorTree) -> TensorDict:
        """Apply sequential Q-learning and return one set of metrics per transition."""
        if batch.batch_size.numel() == 0:
            raise ValueError("Expected at least one transition in batch.")

        states = batch["state"]
        actions = batch["action"]
        next_states = batch["next", "state"]
        rewards = batch["next", "reward"]
        terminations = batch["next", "terminated"]

        # Validate the entire batch before changing any Q-value.
        for name, value in (
            ("state", states),
            ("action", actions),
            ("next/state", next_states),
            ("next/reward", rewards),
            ("next/terminated", terminations),
        ):
            if not isinstance(value, torch.Tensor) or value.shape != batch.batch_size:
                raise ValueError(f"{name} must be a scalar tensor per transition")
            if value.device != self.q_table.device:
                raise ValueError(f"{name} must be on {self.q_table.device}")

        for name, index, size in (
            ("state", states, self.n_states),
            ("action", actions, self.n_actions),
            ("next/state", next_states, self.n_states),
        ):
            if index.dtype != torch.long:
                raise ValueError(f"{name} must have dtype torch.long")
            if ((index < 0) | (index >= size)).any():
                raise ValueError(f"{name} must be in [0, {size})")

        if terminations.dtype != torch.bool:
            raise ValueError("next/terminated must have dtype torch.bool")
        if not rewards.is_floating_point():
            raise ValueError("next/reward must have a floating-point dtype")
        rewards = rewards.to(dtype=self.q_table.dtype)
        if not torch.isfinite(rewards).all():
            raise ValueError("next/reward must contain finite values")

        q_values, targets, errors = [], [], []

        for state, action, next_state, reward, terminated in zip( #
            states.reshape(-1),
            actions.reshape(-1), # flatten all states, actions, etc and join all
            next_states.reshape(-1), # features inside one tuple for each transition
            rewards.reshape(-1),
            terminations.reshape(-1),
            strict=True,
        ):
            # Keep the pre-update value even if another transition revisits this cell.
            current_q = self.q_table[state, action].clone()
            if terminated:
                td_target = reward
            else:
                td_target = reward + self.gamma * self.q_table[next_state].max()
            td_error = td_target - current_q
            self.q_table[state, action] = current_q + self.learning_rate * td_error

            q_values.append(current_q)
            targets.append(td_target)
            errors.append(td_error)

        return TensorDict(
            {
                "current_q_value": torch.stack(q_values).reshape(batch.batch_size),
                "td_target": torch.stack(targets).reshape(batch.batch_size),
                "td_error": torch.stack(errors).reshape(batch.batch_size),
            },
            batch_size=batch.batch_size,
            device=self.q_table.device,
        )

    def state_dict(self) -> dict[str, Any]:
        """Snapshot the update count and Q-values independently of future updates."""
        state = super().state_dict()
        state["q_table"] = self.q_table.clone()
        return state

    @torch.no_grad()
    def load_state_dict(self, state_dict: Mapping[str, Any]) -> None:
        """Restore a checkpoint while preserving references to the shared Q-table."""
        count = state_dict["update_count"]
        table = state_dict["q_table"]
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError("update_count must be a non-negative integer")
        if not isinstance(table, torch.Tensor) or not table.is_floating_point():
            raise TypeError("q_table must be a floating-point tensor")
        if table.shape != self.q_table.shape:
            raise ValueError(f"Expected q_table shape {self.q_table.shape}, got {table.shape}")

        # Check after conversion because a narrower dtype can overflow.
        table = table.to(self.q_table)
        if not torch.isfinite(table).all():
            raise ValueError("q_table must contain only finite values")

        self.q_table.copy_(table) # copy values of saved table in checkpoint to current q_table
        super().load_state_dict(state_dict)
