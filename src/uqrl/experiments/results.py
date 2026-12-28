"""One portable checkpoint table per output directory, including legacy runs."""

import csv
import hashlib
import json
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from filelock import SoftFileLock

from uqrl.envs import FrozenLakeEnv
from uqrl.evaluation.references.exact import frozen_lake_transitions
from uqrl.uncertainty.decomposition import entropy_decomposition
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
    legacy = folder / "metrics.csv"
    if legacy.exists():
        with legacy.open(newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
    else:
        columns = {key: history[key].tolist() for key in METRICS if key in history}
        rows = [dict(zip(columns, values)) for values in zip(*columns.values(), strict=True)]
    total = cfg["training"]["total_frames"]
    frames = [*range(0, total, cfg["evaluation"]["every_frames"]), total]
    if [int(row["frames"]) for row in rows] != frames or history["frames"].tolist() != frames:
        raise ValueError(f"Incomplete or inconsistent checkpoints in {folder}")
    if uq["enabled"]:
        state, action, outcome = uq["transition"]
        lake = FrozenLakeEnv(**{k: v for k, v in env.items() if k != "name"})
        try:
            truth = frozen_lake_transitions(lake)[state, action]
        finally:
            lake.close()
        alpha = history["alpha"][:, state, action].double()
        estimate = alpha / alpha.sum(-1, keepdim=True)
        # Older histories rounded the scalar UQ metrics to float32. Their
        # concentrations retain the original precision, even without a seed CSV.
        if not legacy.exists() and history["probability"].dtype == torch.float32:
            parts = entropy_decomposition(alpha)
            for i, row in enumerate(rows):
                row["probability"] = estimate[i, outcome].item()
                row.update({k: v[i].item() for k, v in parts.items()})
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


def save_metrics(directory: Path, rows: list[dict]) -> None:
    """Write all seeds of one configuration in deterministic checkpoint order."""
    directory.mkdir(parents=True, exist_ok=True)
    rows = sorted(rows, key=lambda row: (int(row["seed"]), int(row["frames"])))
    _publish(directory / "metrics.csv", (
        {key: row[key] for key in ("seed", *METRICS)} for row in rows
    ))


def register(root: Path, folder: Path, cfg: dict, history: dict) -> None:
    """Replace the whole run, keeping other seeds and configurations intact."""
    table = root / "results.csv"
    key = config_id(cfg), str(cfg["seed"])
    fresh = list(_rows(root, folder, cfg, history))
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
        save_metrics(run_folder(root, cfg).parent, local)

    with SoftFileLock(root / ".writing.lock"):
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
            if not (folder / "config.yaml").is_file():
                continue
            cfg = load_config(folder / "config.yaml")
            key = config_id(cfg), cfg["seed"]
            rank = (folder != run_folder(root, cfg), len(folder.parts),
                    folder.name != f"seed_{cfg['seed']}")
            if key not in found or rank < found[key][0]:
                found[key] = rank, folder, cfg
        for _, keys in groupby(sorted(found), key=lambda key: key[0]):
            local = []
            for key in keys:
                _, folder, cfg = found[key]
                history = torch.load(folder / "history.pt", weights_only=True)
                local.extend(_rows(root, folder, cfg, history))
            save_metrics(run_folder(root, cfg).parent, local)
            yield from local

    with SoftFileLock(root / ".writing.lock"):
        _publish(root / "results.csv", imported())
