"""One portable checkpoint table per output directory, including legacy runs."""

import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from filelock import FileLock

from uqrl.envs import FrozenLakeEnv
from uqrl.evaluation.references.exact import frozen_lake_transitions
from uqrl.uncertainty.measures import kl_divergence, total_variation_distance
from uqrl.utils.configuration import load_config


def config_id(cfg: dict) -> str:
    """Identify a numerical experiment independently of its seed and file layout."""
    sections = ("environment", "algorithm", "policy", "training", "evaluation", "uncertainty")
    settings = {k: cfg[k] for k in sections}
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:16]


def approach(cfg: dict) -> str:
    return "uncertainty_aware" if cfg["policy"]["name"] == "optimistic" else "separate"


def run_folder(root: Path, cfg: dict) -> Path:
    lr = cfg["algorithm"]["learning_rate"]
    epsilon = cfg["policy"]["epsilon"]
    return root / f"{approach(cfg)}_lr{lr}_eps{epsilon}_{config_id(cfg)}" / f"seed_{cfg['seed']}"


def indexed_folder(root: Path, cfg: dict) -> Path | None:
    """Find an older directory even if the original YAML had a different name."""
    table = root / "results.csv"
    if table.exists():
        key = config_id(cfg), str(cfg["seed"])
        with table.open(newline="", encoding="utf-8") as file:
            for row in csv.DictReader(file):
                if (row["config_id"], row["seed"]) == key:
                    folder = (root / row["run"]).resolve()
                    if not folder.is_relative_to(root.resolve()):
                        raise ValueError(f"Run outside results directory: {folder}")
                    return folder
    return None


METRICS = (
    "frames", "updates", "success_rate", "mean_return", "mean_episode_length",
    "truncation_rate", "cutoff_rate", "visits", "probability", "total",
    "aleatoric", "epistemic", "transition_tv", "transition_kl",
)


def _rows(root, folder, cfg, history):
    env, uq = cfg["environment"], cfg["uncertainty"]
    metadata = {
        "config_id": config_id(cfg), "approach": approach(cfg), "name": cfg["name"],
        "seed": cfg["seed"], "run": folder.relative_to(root).as_posix(),
        "policy": cfg["policy"]["name"], "epsilon": cfg["policy"]["epsilon"],
        "beta": cfg["policy"].get("beta"), "bonus": cfg["policy"].get("bonus"),
        "learning_rate": cfg["algorithm"]["learning_rate"], "gamma": cfg["algorithm"]["gamma"],
        "map": "/".join(env["desc"]), "is_slippery": env["is_slippery"],
        "max_steps": env["max_steps"], **cfg["training"], **cfg["evaluation"],
        "uq_enabled": uq["enabled"], "prior": uq.get("prior"), "transition": uq.get("transition"),
    }
    with (folder / "metrics.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    total = cfg["training"]["total_frames"]
    frames = [*range(0, total, cfg["evaluation"]["every_frames"]), total]
    if [int(row["frames"]) for row in rows] != frames or history["frames"].tolist() != frames:
        raise ValueError(f"Incomplete or inconsistent checkpoints in {folder}")
    if uq["enabled"]:
        state, action, _ = uq["transition"]
        lake = FrozenLakeEnv(**{k: v for k, v in env.items() if k != "name"})
        try:
            truth = frozen_lake_transitions(lake)[state, action]
        finally:
            lake.close()
        alpha = history["alpha"][:, state, action].double()
        estimate = alpha / alpha.sum(-1, keepdim=True)
        tv = total_variation_distance(estimate, truth)
        kl = kl_divergence(truth, estimate)
        for row, distance, divergence in zip(rows, tv.tolist(), kl.tolist(), strict=True):
            row.update(transition_tv=distance, transition_kl=divergence)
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


def register(root: Path, folder: Path, cfg: dict, history: dict) -> None:
    """Replace the whole run, keeping other seeds and configurations intact."""
    table = root / "results.csv"
    key = config_id(cfg), str(cfg["seed"])

    def updated():
        yield from _rows(root, folder, cfg, history)
        if table.exists():
            with table.open(newline="", encoding="utf-8") as file:
                for row in csv.DictReader(file):
                    if (row["config_id"], row["seed"]) != key:
                        yield row

    with FileLock(root / ".results.lock"):
        _publish(table, updated())


def reindex(root: Path) -> None:
    """Import complete histories recursively. Prefer canonical then shallow seed paths."""
    if not root.is_dir():
        raise FileNotFoundError(root)

    def imported():
        found = {}
        for path in sorted(root.rglob("history.pt")):
            folder = path.parent
            if folder.name.startswith(".training-"):
                continue
            if not all((folder / f).is_file() for f in ("config.yaml", "metrics.csv")):
                continue
            cfg = load_config(folder / "config.yaml")
            key = config_id(cfg), cfg["seed"]
            rank = (folder != run_folder(root, cfg), len(folder.parts),
                    folder.name != f"seed_{cfg['seed']}")
            if key not in found or rank < found[key][0]:
                found[key] = rank, folder, cfg
        for _, folder, cfg in found.values():
            history = torch.load(folder / "history.pt", weights_only=True)
            yield from _rows(root, folder, cfg, history)

    with FileLock(root / ".results.lock"):
        _publish(root / "results.csv", imported())
