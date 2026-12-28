"""Save figures and one policy demonstration independently of training."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from filelock import SoftFileLock
from PIL import Image, ImageDraw

from uqrl.core import EnvBase, PolicyBase, Tensor
from uqrl.envs import FrozenLakeEnv
from uqrl.evaluation.references.exact import frozen_lake_transitions
from uqrl.uncertainty.decomposition import entropy_decomposition
from uqrl.uncertainty.measures import total_variation_distance


def save_rollout(
    media: Path,
    env: EnvBase,
    policy: PolicyBase,
    max_steps: int,
) -> None:
    """Save an optional GIF of a final greedy episode in the media folder."""
    render = getattr(env, "render", None)
    if not callable(render) or (media / "episode.gif").exists():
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


def save_mean_plots(directory: Path, histories: dict[int, Path], cfg: dict) -> None:
    """Render the exact requested set of seeds, including cached training runs.

    histories maps each seed to its history file.
    """
    charts = directory / "mean_plots"
    files = [histories[s] for s in sorted(histories)]
    directory.mkdir(parents=True, exist_ok=True)
    with SoftFileLock(directory / ".plotting.lock"):
        signature = json.dumps({s: path.stat().st_mtime_ns
                                for s, path in zip(sorted(histories), files)}, indent=2)
        manifest = charts / "seeds.json"
        if (manifest.is_file() and manifest.read_text() == signature
                and _complete(charts, cfg["uncertainty"]["enabled"])):
            return
        histories = [torch.load(path, weights_only=True) for path in files]
        env = FrozenLakeEnv(**{k: v for k, v in cfg["environment"].items() if k != "name"})
        try:
            with TemporaryDirectory(dir=directory) as temp:
                staging = Path(temp)
                save_plots(staging, env, histories, cfg["uncertainty"])
                charts.mkdir(exist_ok=True)
                manifest.unlink(missing_ok=True)
                for path in staging.iterdir():
                    path.replace(charts / path.name)
                manifest.write_text(signature)
        finally:
            env.close()


def _complete(charts, uq):
    names = ["learning"]
    if uq:
        names.extend(["actions", "states", "visits_error", "posterior", "interval", "uncertainty"])
    return all((charts / f"{name}.png").is_file() for name in names)


def save_plots(
    charts: Path, env: FrozenLakeEnv, histories: list[dict[str, Tensor]], config: dict
) -> None:
    """Average measurements at shared training checkpoints, excluding terminal states."""
    from matplotlib import pyplot as plt

    from uqrl.evaluation import visualization as plots

    charts.mkdir(exist_ok=True)
    if _complete(charts, config["enabled"]):
        return
    frames = histories[0]["frames"]
    if any(not torch.equal(h["frames"], frames) for h in histories):
        raise ValueError("Cannot average histories with different checkpoints.")

    def save(name, figure):
        try:
            path = charts / f"{name}.png"
            if not path.exists():
                if len(histories) > 1:
                    title = figure.get_suptitle()
                    prefix = f"{title} | " if title else ""
                    figure.suptitle(f"{prefix}Mean over {len(histories)} seeds")
                figure.savefig(path, dpi=150)
        finally:
            plt.close(figure)

    save(
        "learning",
        plots.plot_learning_curve(
            frames,
            torch.stack([h["success_rate"] for h in histories]),
            ylabel="Success rate",
            label="Greedy evaluation",
        ).figure,
    )
    if not config["enabled"]:
        return

    truth = frozen_lake_transitions(env)
    active = torch.tensor([tile in "SF" for tile in "".join(env.desc)])
    final = torch.stack([h["alpha"][-1] for h in histories])
    visits = (final - config["prior"]).sum(-1).round().mean(0)
    error = total_variation_distance(truth, final / final.sum(-1, keepdim=True)).mean(0)
    epistemic = entropy_decomposition(final)["epistemic"].mean(0)
    save(
        "actions",
        plots.plot_action_heatmaps(
            epistemic,
            env.desc,
            title="Epistemic uncertainty by action",
            label="Nats",
            fmt=".3g",
        ),
    )
    save(
        "states",
        plots.plot_state_heatmap(
            epistemic.mean(-1),
            env.desc,
            title="Mean epistemic uncertainty",
            label="Nats",
            fmt=".3g",
        ).figure,
    )
    save(
        "visits_error",
        plots.plot_visits_uncertainty_error(
            visits[active], epistemic[active], error[active]
        ).figure,
    )

    s, a, outcome = config["transition"]
    concentrations = torch.stack([h["alpha"][:, s, a] for h in histories])
    # Checkpoints without a new visit have exactly the same posterior.
    counts = (concentrations - config["prior"]).sum(-1).round().mean(0)
    keep = torch.cat((torch.tensor([True]), counts.diff() > 0))
    counts, concentrations = counts[keep], concentrations[:, keep]
    reference = truth[s, a, outcome].item()
    selected = torch.linspace(0, len(counts) - 1, min(4, len(counts))).round().long()
    ax = plots.plot_posterior_distributions(
        counts[selected], concentrations[:, selected], outcome, truth=reference
    )
    ax.set_title(f"Posterior for P({outcome} | {s}, {a})", loc="left")
    save("posterior", ax.figure)
    ax = plots.plot_credible_interval(counts, concentrations, outcome, truth=reference)
    ax.set_title(
        rf"Probability of transition {s} $\rightarrow$ {outcome} under action {a}", loc="left"
    )
    if len(histories) > 1:
        ax.set_xlabel("Mean visits")
    save("interval", ax.figure)
    ax = plots.plot_uncertainty_curves(counts, entropy_decomposition(concentrations).mean(0))
    ax.set_title(f"State {s}, action {a}: uncertainty over visits", loc="left")
    if len(histories) > 1:
        ax.set_xlabel("Mean visits")
    save("uncertainty", ax.figure)
