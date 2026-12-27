"""Exact transition probabilities for evaluating tabular dynamics."""

import torch

from uqrl.core import Tensor
from uqrl.envs import FrozenLakeEnv


def frozen_lake_transitions(env: FrozenLakeEnv) -> Tensor:
    """Enumerate one-step dynamics before the time limit, with absorbing terminals."""
    cells = "".join(env.desc)
    probabilities = torch.zeros(len(cells), 4, len(cells), dtype=torch.float64)
    turns = (-1, 0, 1) if env.is_slippery else (0,)
    directions = ((0, -1), (1, 0), (0, 1), (-1, 0))
    for state, tile in enumerate(cells):
        if tile in "HG":
            probabilities[state, :, state] = 1
            continue
        row, col = divmod(state, env.ncol)
        for action in range(4):
            for turn in turns:
                dr, dc = directions[(action + turn) % 4]
                r = min(env.nrow - 1, max(0, row + dr))
                c = min(env.ncol - 1, max(0, col + dc))
                # Several directions can hit the same wall.
                probabilities[state, action, r * env.ncol + c] += 1 / len(turns)
    return probabilities
