"""Replay greedy policies from successive FrozenLake training checkpoints."""

from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps

from uqrl.core import Tensor
from uqrl.envs import FrozenLakeEnv
from uqrl.policies.epsilon_greedy import EpsilonGreedyPolicy

INK = "#103850"
TEAL = "#00766d"
MUTED = "#45677b"


def _label(draw, xy, text, size, color=INK, anchor="lt"):
    draw.text(
        xy, text, font=ImageFont.load_default(size=size), fill=color, anchor=anchor
    )


def _policy_map(draw, env, table):
    """Show every tied best direction, with dots for fully undecided cells."""
    cell = min(224 / env.ncol, 168 / env.nrow)
    for state, tile in enumerate("".join(env.desc)):
        row, col = divmod(state, env.ncol)
        x = 592 + (col + 0.5 - env.ncol / 2) * cell
        y = 302 + (row + 0.5) * cell
        r = cell * 0.45
        draw.rounded_rectangle((x - r, y - r, x + r, y + r), radius=4, fill="#e1eff4")
        if tile in "HG":
            _label(draw, (x, y), tile, max(1, int(r)), MUTED, "mm")
            continue
        best = table[state] == table[state].max()
        if best.all():
            draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=MUTED)
            continue
        for action, (dx, dy) in enumerate(((-1, 0), (0, 1), (1, 0), (0, -1))):
            if best[action]:
                tip = (x + dx * r * 0.7, y + dy * r * 0.7)
                draw.line((x, y, *tip), fill=TEAL, width=3)
                for side in (-1, 1):
                    end = (
                        x + (dx + side * dy) * r * 0.35,
                        y + (dy - side * dx) * r * 0.35,
                    )
                    draw.line((*tip, *end), fill=TEAL, width=3)


def _panel(env, history, index):
    image = Image.new("RGB", (740, 536), "#f4f8fa")
    draw = ImageDraw.Draw(image)
    frames = history["frames"]
    rate = history["success_rate"][index].item()
    _label(draw, (20, 19), "FrozenLake  /  Q-learning", 24)
    _label(
        draw,
        (720, 22),
        f"{frames[index]:,} / {frames[-1]:,} training steps",
        17,
        MUTED,
        "rt",
    )
    draw.rectangle((20, 54, 720, 58), fill="#d2e2e8")
    progress = frames[index].item() / frames[-1].item()
    draw.rectangle((20, 54, 20 + 700 * progress, 58), fill=TEAL)

    _label(draw, (480, 84), "EVALUATION SUCCESS", 14, MUTED)
    _label(draw, (480, 109), f"{rate:.1%}", 36, TEAL)
    for y in (166, 206, 246):
        draw.line((480, y, 704, y), fill="#ccdde6")
    # Reveal only measurements already available at this checkpoint.
    points = [
        (480 + 224 * f / frames[-1].item(), 246 - 80 * p)
        for f, p in zip(
            frames[: index + 1].tolist(),
            history["success_rate"][: index + 1].tolist(),
            strict=True,
        )
    ]
    draw.line(points, fill=TEAL, width=3)
    x, y = points[-1]
    draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill=TEAL)
    _label(draw, (480, 277), "GREEDY POLICY", 14, MUTED)
    _policy_map(draw, env, history["q_table"][index])
    _label(draw, (592, 483), "Dot = all actions tied", 14, MUTED, "mt")
    return image


def _checkpoints(tables: Tensor) -> list[int]:
    """Keep the first and last policies and sample changes in the best actions."""
    best = tables == tables.amax(dim=-1, keepdim=True)
    changes = (best[1:] != best[:-1]).flatten(1).any(dim=1)
    candidates = [0, *(changes.nonzero().flatten() + 1).tolist()]
    if candidates[-1] != len(tables) - 1:
        candidates.append(len(tables) - 1)
    indices = torch.linspace(0, len(candidates) - 1, min(len(candidates), 6))
    return [candidates[i] for i in indices.round().long().tolist()]


@torch.no_grad()
def save_learning_gif(
    folder: Path, env: FrozenLakeEnv, history: dict[str, Tensor], seed: int
) -> None:
    """Replay up to six checkpoints in order, without selecting episodes by outcome."""
    indices = _checkpoints(history["q_table"])
    images, durations = [], []
    with torch.random.fork_rng(devices=[]):
        for index in indices:
            # Vary slips and tie breaks reproducibly, independently of training.
            env.set_seed(seed + index)
            torch.default_generator.manual_seed(seed + index)
            policy = EpsilonGreedyPolicy(
                history["q_table"][index], env.action_spec, epsilon=0
            )
            trajectory = env.rollout(env.max_steps, policy)
            panel = _panel(env, history, index)
            length = trajectory.batch_size[0]
            # Bound memory for long rollouts while retaining the terminal state.
            steps = (
                torch.linspace(0, length, min(length + 1, 25)).round().long().tolist()
            )
            for step in steps:
                data = trajectory[0] if step == 0 else trajectory["next"][step - 1]
                board = ImageOps.contain(env.render(data), (432, 432))
                image = panel.copy()
                image.paste(board, (236 - board.width // 2, 290 - board.height // 2))
                draw = ImageDraw.Draw(image)
                status, color = "Start", MUTED
                if step:
                    status = ("Left", "Down", "Right", "Up")[
                        trajectory["action"][step - 1].item()
                    ]
                if step == length:
                    if data["reward"].item():
                        status, color = "Goal reached", TEAL
                    elif data["terminated"].item():
                        status, color = "Fell into a hole", "#bb4228"
                    else:
                        status, color = "Time limit", MUTED
                _label(draw, (20, 511), f"Step {step}   /   {status}", 16, color)
                images.append(image.convert("P", palette=Image.Palette.ADAPTIVE))
                durations.append(1300 if step == length else 550 if step == 0 else 240)

    images[0].save(
        folder / "plots" / "learning.gif",
        save_all=True,
        append_images=images[1:],
        duration=durations,
        loop=0,
    )
