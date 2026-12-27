"""Save figures and one policy demonstration independently of training."""

from pathlib import Path

import torch
from PIL import Image, ImageDraw

from uqrl.core import EnvBase, PolicyBase, Tensor
from uqrl.envs import FrozenLakeEnv
from uqrl.evaluation.references.exact import frozen_lake_transitions
from uqrl.uncertainty.decomposition import entropy_decomposition
from uqrl.uncertainty.measures import total_variation_distance


def save_rollout(
    folder: Path,
    env: EnvBase,
    policy: PolicyBase,
    max_steps: int,
    *,
    images: bool,
    gif: bool,
) -> None:
    """Save initial and final images and a GIF if the environment renders Pillow frames."""
    render = getattr(env, "render", None)
    if not callable(render) or not (images or gif):
        return
    media = folder / "media"
    start_path, final_path = media / "start.png", media / "final.png"
    images = images and not (start_path.exists() and final_path.exists())
    gif = gif and not (media / "episode.gif").exists()
    if not (images or gif):
        return
    policy.reset()
    start = env.reset()
    try:
        first = render(start)
    except NotImplementedError:
        return
    if not isinstance(first, Image.Image):
        return
    trajectory = env.rollout(max_steps, policy, tensordict=start)
    successors = trajectory["next"]
    media.mkdir(exist_ok=True)
    if images:
        if not start_path.exists():
            first.save(start_path)
        if not final_path.exists():
            render(successors[-1]).save(final_path)
    if gif:
        frames = [first, *(render(step) for step in successors)]
        # Keep stationary steps visible even when two consecutive states coincide.
        for i, frame in enumerate(frames):
            draw = ImageDraw.Draw(frame)
            draw.rectangle((0, 0, 62, 18), fill="white")
            draw.text((3, 2), f"Step {i}", fill="black")
        frames[0].save(
            media / "episode.gif",
            save_all=True,
            append_images=frames[1:],
            duration=400,
            loop=0,
        )


def save_plots(
    folder: Path, env: FrozenLakeEnv, history: dict[str, Tensor], config: dict
) -> None:
    """Plot measurements from this run only, excluding terminals from comparisons."""
    from matplotlib import pyplot as plt

    from uqrl.evaluation import visualization as plots

    charts = folder / "plots"
    charts.mkdir(exist_ok=True)
    names = ["learning"]
    if "alpha" in history:
        names.extend(["actions", "states", "visits_error", "posterior", "interval", "uncertainty"])
    if all((charts / f"{name}.png").exists() for name in names):
        return

    def save(name, figure):
        try:
            path = charts / f"{name}.png"
            if not path.exists():
                figure.savefig(path, dpi=150)
        finally:
            plt.close(figure)

    frames = history["frames"]
    save(
        "learning",
        plots.plot_learning_curve(
            frames,
            history["success_rate"],
            ylabel="Success rate",
            label="Greedy evaluation",
        ).figure,
    )
    if "alpha" not in history:
        return

    alpha = history["alpha"]
    truth = frozen_lake_transitions(env)
    active = torch.tensor([tile in "SF" for tile in "".join(env.desc)])
    final = alpha[-1]
    visits = (final - config["prior"]).sum(-1).round()
    error = total_variation_distance(truth, final / final.sum(-1, keepdim=True))
    epistemic = entropy_decomposition(final)["epistemic"]
    save(
        "actions",
        plots.plot_action_heatmaps(
            epistemic,
            env.desc,
            title="Epistemic uncertainty by action",
            label="Nats",
            fmt=".3f",
        ),
    )
    save(
        "states",
        plots.plot_state_heatmap(
            epistemic.mean(-1),
            env.desc,
            title="Mean epistemic uncertainty",
            label="Nats",
            fmt=".3f",
        ).figure,
    )
    save(
        "visits_error",
        plots.plot_visits_uncertainty_error(
            visits[active], epistemic[active], error[active]
        ).figure,
    )

    s, a, outcome = config["transition"]
    concentrations = alpha[:, s, a]
    # Checkpoints without a new visit have exactly the same posterior.
    counts = (concentrations - config["prior"]).sum(-1).round()
    keep = torch.cat((torch.tensor([True]), counts.diff() > 0))
    counts, concentrations = counts[keep], concentrations[keep]
    reference = truth[s, a, outcome].item()
    selected = torch.linspace(0, len(counts) - 1, min(4, len(counts))).round().long()
    ax = plots.plot_posterior_distributions(
        counts[selected], concentrations[selected], outcome, truth=reference
    )
    ax.set_title(f"Posterior for P({outcome} | {s}, {a})", loc="left")
    save("posterior", ax.figure)
    ax = plots.plot_credible_interval(counts, concentrations, outcome, truth=reference)
    ax.set_title(
        rf"Probability of transition {s} $\rightarrow$ {outcome} under action {a}", loc="left"
    )
    save("interval", ax.figure)
    ax = plots.plot_uncertainty_curves(counts, entropy_decomposition(concentrations))
    ax.set_title(f"State {s}, action {a}: uncertainty over visits", loc="left")
    save("uncertainty", ax.figure)
