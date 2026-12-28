"""Check the numbers and axes behind the evaluation figures."""

import matplotlib
import numpy as np
import pytest
import torch

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from uqrl.evaluation.visualization import (
    plot_action_heatmaps,
    plot_credible_interval,
    plot_learning_curve,
    plot_paired_differences,
    plot_posterior_distributions,
    plot_state_heatmap,
    plot_uncertainty_curves,
    plot_visits_uncertainty_error,
)
from uqrl.uncertainty.decomposition import entropy_decomposition


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def test_curve_uses_independent_runs_and_bounded_band():
    x = torch.arange(3)
    y = torch.tensor([[0.0, 1.0, 1.0], [0.0, 0.0, 1.0]])
    ax = plot_learning_curve(x, y)
    np.testing.assert_allclose(ax.lines[0].get_ydata(), [0.0, 0.5, 1.0])
    band = ax.collections[0].get_paths()[0].vertices[:, 1]
    assert band.min() == 0 and band.max() == 1
    assert plot_learning_curve(x, y[0], ax=ax) is ax
    assert len(ax.collections) == 1


def test_paired_differences_use_t_interval_and_keep_first_row_on_top():
    rows = {"a": torch.tensor([0.0, 0.2, 0.4]), "All": torch.tensor([1.0])}
    ax = plot_paired_differences(rows, pooled="All")
    # t quantile for 95% and two degrees of freedom, standard error 0.2 / sqrt(3).
    half = 4.302652729911275 * 0.2 / np.sqrt(3)
    assert len(ax.collections) == 1
    np.testing.assert_allclose(ax.collections[0].get_segments()[0][:, 0], [0.2 - half, 0.2 + half])
    diamond = [line for line in ax.lines if line.get_marker() == "D"]
    assert [line.get_xdata().tolist() for line in diamond] == [[1.0]]
    assert [label.get_text() for label in ax.get_yticklabels()] == ["a", "All"]
    assert ax.get_ylim()[0] > ax.get_ylim()[1]
    with pytest.raises(KeyError):
        plot_paired_differences(rows, pooled="missing")


def test_posterior_and_uncertainty():
    x = torch.tensor([0, 10])
    alpha = torch.tensor([[1.0, 1.0], [3.0, 9.0]])
    parts = entropy_decomposition(alpha)
    curves = plot_uncertainty_curves(x, parts)
    for line, name in zip(
        curves.lines, ("total", "aleatoric", "epistemic"), strict=True
    ):
        np.testing.assert_allclose(line.get_ydata(), parts[name])
    density = plot_posterior_distributions(x, alpha, 0, truth=0.25)
    np.testing.assert_allclose(density.lines[0].get_ydata(), 1.0)
    interval = plot_credible_interval(x, alpha, 0, truth=0.25)
    np.testing.assert_allclose(interval.lines[0].get_ydata(), [0.5, 0.25])
    assert len(interval.collections) == 1
    assert interval.get_xscale() == "symlog"


def test_seed_mixture_keeps_equal_weights_and_between_seed_variation():
    x = torch.tensor([0, 10])
    # Equal mixtures of Beta(1,2) and Beta(2,1) are uniform. At the second
    # checkpoint the two seeds have very different amounts of evidence.
    alpha = torch.tensor([[[1., 2.], [1., 1.]], [[2., 1.], [90., 10.]]])
    density = plot_posterior_distributions(x, alpha, 0)
    np.testing.assert_allclose(density.lines[0].get_ydata(), 1.)
    interval = plot_credible_interval(x, alpha, 0)
    np.testing.assert_allclose(interval.lines[0].get_ydata(), [0.5, 0.7])
    band = interval.collections[0].get_paths()[0].vertices
    limits = band[band[:, 0] == 0, 1]
    np.testing.assert_allclose([limits.min(), limits.max()], [0.025, 0.975])


def test_terminal_cells_do_not_affect_shared_scale():
    desc = ("SFH", "FFG")
    values = torch.arange(24.0).reshape(6, 4)
    state = plot_state_heatmap(values.sum(-1), desc)
    assert state.images[0].get_array().mask.tolist() == [
        [False, False, True],
        [False, False, True],
    ]
    fig = plot_action_heatmaps(values, desc)
    for i, ax in enumerate(fig.axes[:4]):
        assert ax.images[0].get_clim() == (0, 19)
        assert ax.images[0].get_array()[1, 1] == 16 + i


def test_scatter_preserves_pairs_and_colors():
    visits = torch.tensor([[0, 1], [2, 20]])
    error = torch.tensor([[1.0, 0.5], [0.3, 0.1]])
    ax = plot_visits_uncertainty_error(visits, error / 2, error)
    points = ax.collections[0]
    np.testing.assert_allclose(points.get_offsets()[:, 0], visits.flatten())
    np.testing.assert_allclose(points.get_array(), error.flatten())
    with pytest.raises(ValueError):
        plot_visits_uncertainty_error(visits, error[0], error)


def test_science_style_and_latex_safe_percent():
    from uqrl.evaluation.visualization._common import percent

    assert plt.rcParams["xtick.direction"] == "in"
    assert plt.rcParams["axes.grid"]
    with plt.rc_context({"text.usetex": True}):
        assert percent(0.95) == r"95\%"
    with plt.rc_context({"text.usetex": False}):
        assert percent(0.95) == "95%"
