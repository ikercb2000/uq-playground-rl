"""One portable checkpoint table per execution, including legacy runs.

An output directory holds one folder per execution, named by its start time.
Each execution keeps its runs in per_config/, its table in results.csv and its
report in comparison/. A configuration folder holds one config.yaml shared by
its seeds and one history-seed-<seed>.pt per run.
"""

import csv
import hashlib
import json
import os
import shutil
from datetime import datetime
from itertools import groupby
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import torch
import yaml
from filelock import SoftFileLock

from uqrl.envs import FrozenLakeEnv
from uqrl.evaluation.references.exact import frozen_lake_transitions
from uqrl.uncertainty.decomposition import entropy_decomposition
from uqrl.uncertainty.measures import kl_divergence, total_variation_distance
from uqrl.utils.configuration import validate_config


def config_id(cfg: dict) -> str:
    """Identify a numerical experiment independently of its seed and file layout."""
    sections = ("environment", "algorithm", "policy", "training", "evaluation", "uncertainty")
    settings = {k: cfg[k] for k in sections}
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:16]


def approach(cfg: dict) -> str:
    return "uncertainty_aware" if cfg["policy"]["name"] == "optimistic" else "epsilon_greedy"


PER_CONFIG = "per_config"
CONFIG = "config.yaml"
LEGACY = "history.pt"  # One run per folder, with the seed inside config.yaml.


def execution_name() -> str:
    """Name a new execution by its start time. The names sort chronologically."""
    return datetime.now().strftime("%Y%m%d-%H%M%S-%f")


def is_execution(path: Path) -> bool:
    return (path / "results.csv").is_file() or (path / PER_CONFIG).is_dir()


def latest_execution(base: Path) -> Path:
    """Return base if it is an execution, else its most recent execution."""
    if is_execution(base):
        return base
    executions = []
    if base.is_dir():
        executions = sorted(p for p in base.iterdir() if p.is_dir() and is_execution(p))
    if not executions:
        raise FileNotFoundError(f"No executions under {base}")
    return executions[-1]


def config_folder(root: Path, cfg: dict) -> Path:
    lr = cfg["algorithm"]["learning_rate"]
    epsilon = cfg["policy"]["epsilon"]
    return root / PER_CONFIG / f"{approach(cfg)}_lr{lr}_eps{epsilon}_{config_id(cfg)}"


def run_file(root: Path, cfg: dict) -> Path:
    """The history of one seed. It is the only file that differs between seeds."""
    return config_folder(root, cfg) / f"history-seed-{cfg['seed']}.pt"


def save_config(folder: Path, cfg: dict) -> None:
    """Write the settings shared by every seed in a configuration folder once."""
    path = folder / CONFIG
    if path.is_file():
        return
    folder.mkdir(parents=True, exist_ok=True)
    shared = {key: value for key, value in cfg.items() if key != "seed"}
    with NamedTemporaryFile("w", dir=folder, prefix=".config-", delete=False,
                            encoding="utf-8") as file:
        file.write("# Shared by every history-seed-<seed>.pt in this folder.\n")
        yaml.safe_dump(shared, file, sort_keys=False)
    # Seeds of one configuration may finish together. Each publish is complete.
    os.replace(file.name, path)


def load_run_config(history: Path) -> dict:
    """Read one run's settings, taking the seed from the file name when present."""
    data = yaml.safe_load((history.parent / CONFIG).read_text(encoding="utf-8"))
    if history.name != LEGACY:
        data["seed"] = int(history.stem.removeprefix("history-seed-"))
    return validate_config(data)


def indexed_run(root: Path, cfg: dict) -> Path | None:
    """Find a registered history even if the original YAML had a different name."""
    table = root / "results.csv"
    if table.exists():
        key = config_id(cfg), str(cfg["seed"])
        with table.open(newline="", encoding="utf-8") as file:
            for row in csv.DictReader(file):
                if (row["config_id"], row["seed"]) == key:
                    path = (root / row["run"]).resolve()
                    if not path.is_relative_to(root.resolve()):
                        raise ValueError(f"Run outside results directory: {path}")
                    # Older tables name the run folder rather than its history.
                    return path / LEGACY if path.is_dir() else path
    return None


def _link(source, target):
    # Hard links share files without copying. Fall back across file systems.
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def link_previous(root: Path, cfg: dict) -> Path | None:
    """Link the newest other execution's history of this run into root, if one exists.

    Only the history is shared, so deleting either execution leaves the other
    complete. Figures follow the new execution's own output settings.
    """
    target = run_file(root, cfg)
    if target.exists():
        return None
    for execution in sorted(root.parent.iterdir(), reverse=True):
        if execution == root or not (execution / "results.csv").is_file():
            continue
        source = indexed_run(execution, cfg)
        if source is None or not source.is_file():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=target.parent, prefix=".linking-") as temp:
            staging = Path(temp) / target.name
            _link(source, staging)
            staging.rename(target)
        return target
    return None


METRICS = (
    "frames", "updates", "success_rate", "mean_return", "mean_episode_length",
    "truncation_rate", "cutoff_rate", "visits", "probability", "total",
    "aleatoric", "epistemic", "transition_tv", "transition_kl",
    "pairs_100", "mean_transition_tv",
)


def _rows(root, path, cfg, history):
    env, uq = cfg["environment"], cfg["uncertainty"]
    metadata = {
        "config_id": config_id(cfg), "approach": approach(cfg), "name": cfg["name"],
        "seed": cfg["seed"], "run": path.relative_to(root).as_posix(),
        "policy": cfg["policy"]["name"], "epsilon": cfg["policy"]["epsilon"],
        "beta": cfg["policy"].get("beta"), "bonus": cfg["policy"].get("bonus"),
        "learning_rate": cfg["algorithm"]["learning_rate"], "gamma": cfg["algorithm"]["gamma"],
        "map": "/".join(env["desc"]), "is_slippery": env["is_slippery"],
        "max_steps": env["max_steps"], **cfg["training"], **cfg["evaluation"],
        "uq_enabled": uq["enabled"], "prior": uq.get("prior"), "transition": uq.get("transition"),
    }
    # Only the oldest layouts kept one metrics.csv per seed next to history.pt.
    legacy = path.parent / "metrics.csv"
    from_csv = path.name == LEGACY and legacy.exists()
    if from_csv:
        with legacy.open(newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
    else:
        columns = {key: history[key].tolist() for key in METRICS if key in history}
        rows = [dict(zip(columns, values)) for values in zip(*columns.values(), strict=True)]
    total = cfg["training"]["total_frames"]
    frames = [*range(0, total, cfg["evaluation"]["every_frames"]), total]
    if [int(row["frames"]) for row in rows] != frames or history["frames"].tolist() != frames:
        raise ValueError(f"Incomplete or inconsistent checkpoints in {path}")
    if uq["enabled"]:
        state, action, outcome = uq["transition"]
        lake = FrozenLakeEnv(**{k: v for k, v in env.items() if k != "name"})
        try:
            truth = frozen_lake_transitions(lake)
        finally:
            lake.close()
        alpha = history["alpha"].double()
        posterior = alpha / alpha.sum(-1, keepdim=True)
        estimate = posterior[:, state, action]
        # Older histories rounded the scalar UQ metrics to float32. Their
        # concentrations retain the original precision, even without a seed CSV.
        if not from_csv and history["probability"].dtype == torch.float32:
            parts = entropy_decomposition(alpha[:, state, action])
            for i, row in enumerate(rows):
                row["probability"] = estimate[i, outcome].item()
                row.update({k: v[i].item() for k, v in parts.items()})
        tv = total_variation_distance(posterior, truth)
        kl = kl_divergence(truth[state, action], estimate)
        # Include unvisited pairs at their prior, but never absorbing states.
        active = torch.tensor([tile in "SF" for tile in "".join(env["desc"])])
        visits = (alpha.sum(-1) - alpha.size(-1) * uq["prior"]).round()
        covered = (visits[:, active] >= 100).sum((1, 2))
        mean_tv = tv[:, active].mean((1, 2))
        for i, row in enumerate(rows):
            row.update(transition_tv=tv[i, state, action].item(), transition_kl=kl[i].item(),
                       pairs_100=covered[i].item(), mean_transition_tv=mean_tv[i].item())
    for row in rows:
        yield {**metadata, **{key: row.get(key) for key in METRICS}}


def _publish(table: Path, rows) -> None:
    """Publish a complete snapshot, keeping the previous table on failure."""
    with TemporaryDirectory(dir=table.parent) as temp:
        snapshot = Path(temp) / table.name
        with snapshot.open("w", newline="", encoding="utf-8") as file:
            first = next(rows, None)
            if first is None:
                raise ValueError(f"No complete experiments under {table.parent}")
            writer = csv.DictWriter(file, fieldnames=first.keys())
            writer.writeheader()
            writer.writerow(first)
            writer.writerows(rows)
        snapshot.replace(table)


def save_metrics(directory: Path, rows: list[dict]) -> None:
    """Write all seeds of one configuration in deterministic checkpoint order."""
    directory.mkdir(parents=True, exist_ok=True)
    rows = sorted(rows, key=lambda row: (int(row["seed"]), int(row["frames"])))
    _publish(directory / "metrics.csv", (
        {key: row.get(key) for key in ("seed", *METRICS)} for row in rows
    ))


def register(root: Path, path: Path, cfg: dict, history: dict) -> None:
    """Replace the whole run, keeping other seeds and configurations intact."""
    table = root / "results.csv"
    key = config_id(cfg), str(cfg["seed"])
    fresh = list(_rows(root, path, cfg, history))
    local = list(fresh)

    def updated():
        yield from fresh
        if table.exists():
            with table.open(newline="", encoding="utf-8") as file:
                for row in csv.DictReader(file):
                    if (row["config_id"], row["seed"]) != key:
                        if row["config_id"] == key[0]:
                            local.append(row)
                        yield row

        # Publish the configuration first. A retry can recover a missing global entry.
        save_metrics(config_folder(root, cfg), local)

    with SoftFileLock(root / ".writing.lock"):
        _publish(table, updated())


def reindex(root: Path) -> None:
    """Import complete histories recursively. Prefer the current layout, then shallow paths."""
    if not root.is_dir():
        raise FileNotFoundError(root)

    def imported():
        found = {}
        for path in sorted(root.rglob("history*.pt")):
            if path.name != LEGACY and not path.name.startswith("history-seed-"):
                continue
            if any(part.startswith(".") for part in path.relative_to(root).parts):
                continue
            if not (path.parent / CONFIG).is_file():
                continue
            cfg = load_run_config(path)
            key = config_id(cfg), cfg["seed"]
            rank = (path != run_file(root, cfg), len(path.parts), path.name == LEGACY)
            if key not in found or rank < found[key][0]:
                found[key] = rank, path, cfg
        for _, keys in groupby(sorted(found), key=lambda key: key[0]):
            local = []
            for key in keys:
                _, path, cfg = found[key]
                history = torch.load(path, weights_only=True)
                local.extend(_rows(root, path, cfg, history))
            save_metrics(config_folder(root, cfg), local)
            yield from local

    with SoftFileLock(root / ".writing.lock"):
        _publish(root / "results.csv", imported())
