# import packages
from collections.abc import Sequence
from typing import Literal, Self
import numpy as np
import torch
from PIL import Image
from tensordict import TensorDict

# import modules
from uqrl.core import CompositeSpec, Device, EnvBase, Shape, TensorSpec, TensorTree
from .utils.rendering import draw_lake

# frozen lake environment class
class FrozenLakeEnv(EnvBase):
    """Cross a frozen lake and earn one reward on entering the goal.

    Positions are numbered by row, starting at zero. Actions 0, 1, 2, 3
    mean left, down, right and up. The observation is the current position.
    The state also tracks elapsed steps for the time limit. Finished entries
    stay in place with zero reward until reset.
    """

    def __init__(
        self,
        desc: Sequence[str] = ("SFFF", "FHFH", "FFFH", "HFFG"), # map description
        *, # where S is start, F is normal tile, H is hole, and G is final goal.
        is_slippery: bool = True,
        max_steps: int | None = 100,
        batch_size: Shape = (),
        device: Device = "cpu",
    ) -> None:
        if isinstance(desc, str) or not desc or not desc[0]:
            raise ValueError("Provide a non-empty sequence of map rows")
        self.desc = tuple(desc)
        self.nrow, self.ncol = len(desc), len(desc[0])
        if any(len(row) != self.ncol for row in desc):
            raise ValueError("Map rows must have equal length")
        cells = "".join(desc)
        if set(cells) - set("SFHG") or cells.count("S") != 1 or cells.count("G") != 1:
            raise ValueError("Expected one S, one G and only F or H elsewhere")
        if max_steps is not None and (not isinstance(max_steps, int) or max_steps < 1):
            raise ValueError("max_steps must be a positive integer or None")

        self.is_slippery = is_slippery
        self.max_steps = max_steps
        self.start = cells.index("S")
        self.goal = cells.index("G")
        # Use the resolved device index for spec checks on accelerators.
        self._terminal = torch.tensor([c in "HG" for c in cells], device=device)
        position = TensorSpec(dtype=torch.long, space=(0, len(cells) - 1))
        super().__init__(
            device=self._terminal.device,
            batch_size=batch_size,
            observation_spec=position,
            state_spec=CompositeSpec(
                {"state": position, "step_count": TensorSpec(dtype=torch.long)}
            ),
            action_spec=TensorSpec(dtype=torch.long, space=(0, 3)),
            reward_spec=TensorSpec(space=(0.0, 1.0)),
        )
        self._directions = torch.tensor(
            [(0, -1), (1, 0), (0, 1), (-1, 0)], device=self.device
        )

    def _reset(self, tensordict: TensorTree | None) -> TensorDict:
        """Start all entries at S with zero elapsed steps."""
        data = self.state_spec.zero(self.batch_size)
        data["state"].fill_(self.start)
        return data.set("observation", data["state"].clone())

    def _step(self, tensordict: TensorTree) -> TensorDict:
        """Apply one action per active entry and return its successor."""
        if not self.action_spec.is_in(tensordict):
            raise ValueError("Expected one integer action in [0, 3] per environment")
        if not self.state_spec.is_in(tensordict):
            raise ValueError("Expected a valid state and step_count from reset or next")
        state = tensordict["state"]
        count = tensordict["step_count"]
        action = tensordict["action"]
        if self.is_slippery:
            # Rotating by one action index turns left or right.
            turn = torch.randint(
                -1, 2, self.batch_size, device=self.device, generator=self._generator
            )
            action = (action + turn) % 4

        dr, dc = self._directions[action].unbind(-1)
        row = (state // self.ncol + dr).clamp(0, self.nrow - 1)
        col = (state % self.ncol + dc).clamp(0, self.ncol - 1)

        # A finished entry must not collect the goal reward twice.
        active = ~self._terminal[state]
        if self.max_steps is not None:
            active = active & (count < self.max_steps)
        position = torch.where(active, row * self.ncol + col, state)
        count = count + active.long()
        terminated = self._terminal[position]
        truncated = torch.zeros_like(terminated)
        if self.max_steps is not None:
            truncated = (count >= self.max_steps) & ~terminated

        return TensorDict(
            {
                "state": position,
                "observation": position.clone(),
                "step_count": count,
                "reward": (active & (position == self.goal)).float(),
                "terminated": terminated,
                "truncated": truncated,
            },
            batch_size=self.batch_size,
            device=self.device,
        )

    def _set_seed(self, seed: int) -> None:
        """Slips share the generator already seeded by EnvBase.set_seed."""

    def to(self, device: Device) -> Self:
        """Move the map and direction lookup tables with the specs."""
        self._terminal = self._terminal.to(device)
        super().to(self._terminal.device)
        self._directions = self._directions.to(self.device)
        return self

    def render(
        self,
        data: TensorTree,
        mode: Literal["image", "rgb_array", "ansi"] = "image",
    ) -> Image.Image | np.ndarray | str:
        """Render one state, e.g. env.render(trajectory[2]["next"]).

        Select a single batch entry before rendering. The default Pillow
        image displays inline in notebooks and supports save() and show().
        In text mode brackets mark the agent's tile.
        """
        state = data["state"]
        if state.ndim or not self.state_spec["state"].is_in(state):
            raise ValueError("Select one valid scalar state before rendering")
        index = state.item()
        if mode == "ansi":
            tiles = [
                f"[{tile}]" if i == index else f" {tile} "
                for i, tile in enumerate("".join(self.desc))
            ]
            return "\n".join(
                "".join(tiles[i : i + self.ncol])
                for i in range(0, len(tiles), self.ncol)
            )
        if mode not in ("image", "rgb_array"):
            raise ValueError("Expected image, rgb_array or ansi")
        image = draw_lake(self.desc, index)
        return np.asarray(image) if mode == "rgb_array" else image
