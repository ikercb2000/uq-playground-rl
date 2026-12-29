"""Overview figures for the FrozenLake epistemic exploration experiment."""

from collections.abc import Mapping, Sequence

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.colors import CenteredNorm
from matplotlib.figure import Figure
from matplotlib.ticker import LogLocator, NullLocator, StrMethodFormatter

from uqrl.core import Tensor

from ._common import COMPARISON_COLORS, HEATMAP_CMAP, INK, array, heatmap_text, percent
from .sensitivity import _t_half_width

# Match each family's first curve in the default learning-rate comparison.
POLICY_COLORS = {
    "standard": COMPARISON_COLORS[0],
    "hybrid": COMPARISON_COLORS[4],
    "pure": COMPARISON_COLORS[1],
}
_POLICIES = {
    "standard": (r"Standard $\varepsilon$-greedy", "s"),
    "hybrid": (r"Hybrid ($\varepsilon > 0$)", "o"),
    "pure": (r"Pure epistemic ($\varepsilon = 0$)", "D"),
}


def plot_coverage_error(
    frames: Tensor, curves: Mapping[str, Sequence[Tensor]], *, pairs: int, log_tv: bool = True,
) -> Figure:
    """Plot coverage and TV for 'standard', 'hybrid' and 'pure' policies.

    Each policy supplies two mean curves aligned with frames, first the number of
    nonterminal pairs visited at least 100 times, then the mean TV over all pairs.
    """
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), layout="constrained")
    x = array(frames, 1)
    thousands = x[-1] >= 1000
    if thousands:
        x = x / 1000
    marks = np.unique(np.linspace(0, len(x) - 1, 6, dtype=int))[1:]
    axes[0].set_title(r"State-action pairs with $\geq 100$ visits")
    axes[0].set_yticks(np.linspace(0, pairs, 5))
    axes[0].set_ylim(0, pairs)
    axes[1].set_title("Mean transition error (TV distance)")
    if log_tv:
        axes[1].set_yscale("log")
        axes[1].yaxis.set_minor_locator(LogLocator(subs=(2, 3, 5, 8)))
        axes[1].yaxis.set_minor_formatter(StrMethodFormatter("{x:g}"))
        axes[1].yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    for i, ax in enumerate(axes):
        for key, (label, marker) in _POLICIES.items():
            if key not in curves:
                continue
            y = array(curves[key][i], 1)
            ax.plot(x, y, marker=marker, markevery=marks, color=POLICY_COLORS[key],
                    lw=2, ms=5, label=label)
        ax.set_xlim(0, 1.02 * x[-1])
        # Stagger the end labels in axis coordinates, including on the log scale.
        ends = sorted((line.get_ydata()[-1], line.get_color()) for line in ax.lines)
        previous = -0.07
        for j, (value, color) in enumerate(ends):
            pos = ax.transAxes.inverted().transform(ax.transData.transform((0, value)))[1]
            pos = min(max(pos, previous + 0.07), 1 - 0.07 * (len(ends) - j - 1))
            ax.text(1.02, pos, f"{value:.1f}" if i == 0 else f"{value:.3f}",
                    transform=ax.transAxes, va="center", color=color)
            previous = pos
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=3)
    fig.supxlabel("Training steps" + (" (thousands)" if thousands else ""))
    return fig


def plot_epsilon_averaged(
    cells: Mapping[tuple[float, float], tuple[float, float, float]], *, pairs: int,
) -> Figure:
    """Show final hybrid gains by (learning rate, beta), with zero centred per metric.

    Supply the success gain in percentage points, extra pairs and absolute TV
    reduction for each available cell. Missing combinations remain blank.
    """
    rates = sorted({lr for lr, beta in cells})
    betas = sorted({beta for lr, beta in cells})
    titles = ["Success rate\n(percentage points)",
              r"Pairs with $\geq 100$ visits" + f"\n(out of {pairs})",
              "TV error reduction\n(absolute decrease)"]
    fig, axes = plt.subplots(1, 3, sharey=True, layout="constrained",
                             figsize=(max(11, 2.6 * len(betas)), max(3.3, 1.5 + 0.55 * len(rates))))
    fig.get_layout_engine().set(wspace=0.07)
    for i, ax in enumerate(axes):
        grid = np.full((len(rates), len(betas)), np.nan)
        for (lr, beta), values in cells.items():
            grid[rates.index(lr), betas.index(beta)] = values[i]
        limit = np.nanmax(np.abs(grid)) or 1
        norm = CenteredNorm(halfrange=limit)
        ax.imshow(grid, cmap=HEATMAP_CMAP, norm=norm, aspect="auto")
        ax.set_title(titles[i], pad=9)
        ax.set_xticks(range(len(betas)), [str(beta) for beta in betas])
        ax.set_yticks(range(len(rates)), [str(lr) for lr in rates])
        ax.grid(False)
        ax.set_xticks(np.arange(len(betas) + 1) - 0.5, minor=True)
        ax.set_yticks(np.arange(len(rates) + 1) - 0.5, minor=True)
        ax.grid(which="minor", color="white", lw=1.5, ls="-", alpha=1)
        ax.tick_params(which="both", length=0)
        ax.spines[:].set_visible(False)
        for (r, c), v in np.ndenumerate(grid):
            if np.isfinite(v):
                text = f"{v:+.3f}" if i == 2 else f"{v:+.1f}"
                ax.text(c, r, "$" + text + "$", ha="center", va="center",
                        color=heatmap_text(norm(v)), fontsize=11)
    axes[0].set_ylabel("Learning rate")
    fig.supxlabel(r"Epistemic bonus weight $\beta$")
    return fig


def plot_success_differences(
    effects: Mapping[str, Sequence[Mapping[str, Tensor]]], *, evaluations: int, steps: int,
) -> Figure:
    """Compare 'hybrid' and 'pure' success differences against epsilon-greedy.

    Each policy supplies two mappings (mean over time, final) from learning rate
    labels or 'All' to per-seed differences in probability units.
    """
    labels = set().union(*(panels[0] for panels in effects.values()))
    rows = sorted(labels - {"All"}, key=float)
    if "All" in labels:
        rows.append("All")
    fig, axes = plt.subplots(1, 2, sharex=True, sharey=True, layout="constrained",
                             figsize=(11, 1.6 + 0.7 * len(rows)))
    titles = [f"Mean over {evaluations} evaluations", f"Final evaluation at {steps:,} steps"]
    for i, ax in enumerate(axes):
        ax.set_title(titles[i])
        ax.axvline(0, color=INK, lw=1.2)
        ax.set_yticks(range(len(rows)), rows)
        ax.set_ylim(len(rows) - 0.5, -0.5)
        ax.yaxis.set_minor_locator(NullLocator())
        ax.grid(False, axis="y")
        if "All" in labels:
            ax.axhspan(len(rows) - 1.5, len(rows) - 0.5, color=INK, alpha=0.06, zorder=0)
        for key, offset in (("hybrid", -0.17), ("pure", 0.17)):
            label, marker = _POLICIES[key]
            color = POLICY_COLORS[key]
            for name, data in effects[key][i].items():
                values = 100 * array(data, 1)
                y = rows.index(name) + offset
                ax.errorbar(values.mean(), y, xerr=_t_half_width(values, 0.95),
                            fmt=marker, color=color, ms=7 if name == "All" else 6,
                            lw=1.8, capsize=4, capthick=1.4, label=label)
                ax.text(1.02, y, f"${values.mean():+.1f}$",
                        transform=ax.get_yaxis_transform(), va="center", color=color)
                label = None
    axes[0].set_ylabel("Learning rate")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=2)
    fig.supxlabel(r"Success rate difference from standard $\varepsilon$-greedy "
                  f"(percentage points, {percent(0.95)} t intervals)")
    return fig
