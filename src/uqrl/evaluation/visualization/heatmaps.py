"""Spatial summaries for rectangular FrozenLake maps."""

from collections.abc import Sequence

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from matplotlib.colors import Normalize
from matplotlib.figure import Figure

from uqrl.core import Tensor

from ._common import INK, array


def _grid(values: Tensor, desc: Sequence[str]) -> np.ma.MaskedArray:
    if not desc or not desc[0] or any(len(row) != len(desc[0]) for row in desc):
        raise ValueError("Expected a non-empty rectangular map.")
    rows, cols = len(desc), len(desc[0])
    if values.shape[0] != rows * cols:
        raise ValueError("Expected one entry per map cell.")
    data = array(values).reshape(rows, cols, -1)
    # Terminal cells have no decision to evaluate and must not affect the scale.
    terminal = np.array([[tile in "HG" for tile in row] for row in desc])
    return np.ma.array(data, mask=np.broadcast_to(terminal[..., None], data.shape))


def _draw(ax: Axes, grid, desc, title, norm, fmt):
    image = ax.imshow(grid, cmap="viridis", norm=norm)
    ax.set_facecolor("#e6edf2")
    ax.set_title(title, color=INK, weight="bold", pad=10)
    ax.set(xticks=[], yticks=[])
    ax.set_xticks(np.arange(grid.shape[1] + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(grid.shape[0] + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)
    ax.spines[:].set_visible(False)
    for (r, c), _ in np.ndenumerate(grid):
        tile = desc[r][c]
        if tile in "HG":
            label, color = tile, INK
        else:
            value = grid[r, c]
            label = ("S\n" if tile == "S" else "") + format(value, fmt)
            color = "white" if norm(value) < 0.55 else "#071725"
        ax.text(c, r, label, ha="center", va="center", color=color, weight="bold")
    return image


def plot_state_heatmap(
    values: Tensor,
    desc: Sequence[str],
    *,
    title: str = "State values",
    label: str = "Value",
    fmt: str = ".2f",
    ax: Axes | None = None,
) -> Axes:
    """Map one scalar per state in row-major order. Reduce actions beforehand."""
    if values.ndim != 1:
        raise ValueError("Expected values shaped [states].")
    grid = _grid(values, desc)[..., 0]
    if ax is None:
        _, ax = plt.subplots(figsize=(5.4, 4.5), layout="constrained")
    image = _draw(ax, grid, desc, title, Normalize(grid.min(), grid.max()), fmt)
    ax.figure.colorbar(image, ax=ax, label=label, shrink=0.85)
    return ax


def plot_action_heatmaps(
    values: Tensor,
    desc: Sequence[str],
    *,
    title: str = "State-action values",
    label: str = "Value",
    fmt: str = ".2f",
    actions: Sequence[str] = ("Left", "Down", "Right", "Up"),
) -> Figure:
    """Compare four [states, actions] maps with a shared color scale."""
    if values.ndim != 2 or values.shape[1] != 4 or len(actions) != 4:
        raise ValueError("Expected values shaped [states, 4] and four labels.")
    grid = _grid(values, desc)
    norm = Normalize(grid.min(), grid.max())
    fig, axes = plt.subplots(2, 2, figsize=(8, 7.5), layout="constrained")
    fig.suptitle(title, weight="bold", color=INK, fontsize=15)
    for i, ax in enumerate(axes.flat):
        image = _draw(ax, grid[..., i], desc, actions[i], norm, fmt)
    fig.colorbar(image, ax=axes, label=label, shrink=0.8)
    return fig
