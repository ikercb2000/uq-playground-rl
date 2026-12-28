"""Expand a YAML experiment into validated, independent single-run settings."""

from copy import deepcopy
from itertools import product
from pathlib import Path

import yaml

from uqrl.envs import FrozenLakeEnv
from uqrl.utils.configuration import validate_config

from .results import config_id

SECTIONS = ("environment", "algorithm", "policy", "training", "evaluation", "uncertainty")
# These fields are lists even in a single run. Use separate sections for alternatives.
ATOMIC = {("environment", "desc"), ("uncertainty", "transition")}


def _choices(value, field):
    if not isinstance(value, list):
        return [value]
    if not value:
        raise ValueError(f"Empty list of choices for {field}.")
    return value


def _expand_section(key, value, overrides):
    for entry in _choices(value, key):
        if not isinstance(entry, dict):
            raise TypeError(f"Expected a mapping for each {key} entry.")
        fields = entry | overrides
        choices = [
            [v] if (key, k) in ATOMIC else _choices(v, f"{key}.{k}")
            for k, v in fields.items()
        ]
        for values in product(*choices):
            yield dict(zip(fields, values))


def load_plan(path: Path, *, seeds=None, epsilons=None, learning_rates=None) -> list[dict]:
    """Validate all variants before training. Each variant replaces whole sections."""
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise TypeError("Expected a YAML mapping.")
    variants = data.pop("variants", [{}])
    if not isinstance(variants, list) or not variants:
        raise ValueError("Expected a non-empty list of variants.")
    overrides = {}
    if epsilons is not None:
        overrides["policy"] = {"epsilon": epsilons}
    if learning_rates is not None:
        overrides["algorithm"] = {"learning_rate": learning_rates}

    runs = {}
    checked_environments = set()
    for index, variant in enumerate(variants, 1):
        if not isinstance(variant, dict) or set(variant) - {*SECTIONS, "seed"}:
            raise ValueError(f"Variant {index} must contain only run sections or seed.")
        settings = data | variant
        if seeds is not None:
            settings["seed"] = seeds
        axes = {}
        for key in SECTIONS:
            if key in settings:
                axes[key] = _expand_section(key, settings.pop(key), overrides.get(key, {}))
        axes["seed"] = _choices(settings.pop("seed", None), "seed")
        for values in product(*axes.values()):
            cfg = deepcopy(settings | dict(zip(axes, values)))
            try:
                validate_config(cfg)
                # Catch invalid map geometry before a potentially long sweep begins.
                env = cfg["environment"]
                desc = tuple(env["desc"])
                if desc not in checked_environments:
                    FrozenLakeEnv(desc).close()
                    checked_environments.add(desc)
            except (TypeError, ValueError) as error:
                raise type(error)(f"Variant {index}: {error}") from error
            runs.setdefault((config_id(cfg), cfg["seed"]), cfg)
    return list(runs.values())
