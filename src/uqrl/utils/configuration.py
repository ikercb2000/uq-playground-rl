"""Read and validate the supported online experiment configuration."""

from math import isfinite
from pathlib import Path

import yaml

# Curves that the comparison can draw on a logarithmic y-axis.
LOG_SCALE = (
    "success_rate", "mean_return", "mean_episode_length",
    "visits", "epistemic", "transition_tv", "transition_kl",
)


def load_config(path: Path) -> dict:
    """Load a YAML experiment without importing or executing user-supplied code."""
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    return validate_config(config)


def validate_config(config: dict) -> dict:
    """Apply defaults and validate settings, including any sweep overrides."""
    sections = {
        "environment": {"name", "desc", "is_slippery", "max_steps"},
        "algorithm": {"name", "learning_rate", "gamma"},
        "policy": {"name", "epsilon"},
        "training": {"total_frames"},
        "evaluation": {"every_frames", "episodes"},
        "uncertainty": {"name", "enabled", "prior", "transition"},
        "output": {"plots", "gif", "log_scale"},
    }
    if not isinstance(config, dict):
        raise TypeError("Expected a YAML mapping.")
    config.setdefault("output_dir", "runs")
    config.setdefault("output", {})
    config.setdefault("uncertainty", {})
    expected = set(sections) | {"seed", "name", "output_dir"}
    if set(config) != expected:
        raise ValueError(
            f"Missing or unknown configuration fields: {set(config) ^ expected}"
        )
    for key, fields in sections.items():
        section = config[key]
        if not isinstance(section, dict):
            raise TypeError(f"Expected a mapping for {key}.")
        if key == "policy" and section.get("name") == "optimistic":
            fields = {"name", "beta", "bonus", "epsilon"}
            section.setdefault("bonus", "count")
            section.setdefault("epsilon", 0.0)
        if key == "output":
            # Legacy snapshots can contain this retired switch.
            if "images" in section:
                fields = fields | {"images"}
            section.setdefault("log_scale", [])
            for field in fields:
                section.setdefault(field, True)
        if key == "uncertainty":
            section.setdefault("enabled", bool(section))
            if not section["enabled"]:
                fields = {"enabled"} | (fields & section.keys())
        if set(section) != fields:
            raise ValueError(
                f"Missing or unknown fields in {key}: {set(section) ^ fields}"
            )

    name = config["name"]
    if (
        not isinstance(name, str)
        or not name
        or not all(c.isalnum() or c in "_-" for c in name)
    ):
        raise ValueError("Use letters, numbers, underscores or hyphens in name.")
    if not isinstance(config["output_dir"], str) or not config["output_dir"]:
        raise ValueError("output_dir must be a non-empty path.")
    if type(config["seed"]) is not int or not 0 <= config["seed"] < 2**63:
        raise ValueError("seed must be a non-negative 63-bit integer.")

    env, uq = config["environment"], config["uncertainty"]
    for key, supported in (
        ("environment", "frozen_lake"),
        ("algorithm", "tabular_q_learning"),
        ("uncertainty", "dirichlet"),
    ):
        if config[key].get("name", supported) != supported:
            raise ValueError(f"Unsupported {key}. Expected {supported}.")
    output = config["output"]
    if type(output["plots"]) is not bool and output["plots"] not in ("mean", "per_seed"):
        raise ValueError("output.plots must be mean, per_seed, true or false.")
    scale = output["log_scale"]
    if not isinstance(scale, list) or not set(scale) <= set(LOG_SCALE):
        raise ValueError(f"output.log_scale must be a list of: {', '.join(LOG_SCALE)}.")
    for flag in (env["is_slippery"], uq["enabled"], output["gif"], output.get("images", False)):
        if not isinstance(flag, bool):
            raise TypeError("Use YAML booleans for switches.")
    policy = config["policy"]
    if policy["name"] == "optimistic":
        if not uq["enabled"]:
            raise ValueError("The optimistic policy requires uncertainty.enabled.")
        if policy["bonus"] not in ("count", "epistemic"):
            raise ValueError("Expected a count or epistemic bonus.")
    elif policy["name"] != "epsilon_greedy":
        raise ValueError("Expected epsilon_greedy or optimistic policy.")
    for key, value in {
        "max_steps": env["max_steps"],
        **config["training"],
        **config["evaluation"],
    }.items():
        if type(value) is not int or value < 1:
            raise ValueError(f"{key} must be a positive integer.")
    for key, value in (
        ("learning_rate", config["algorithm"]["learning_rate"]),
        ("gamma", config["algorithm"]["gamma"]),
        ("epsilon", policy.get("epsilon", 0)),
        ("beta", policy.get("beta", 0)),
        ("prior", uq.get("prior", 1)),
    ):
        if type(value) not in (int, float) or not isfinite(value) or value < 0:
            raise ValueError(f"Invalid {key}.")
        if (
            key in ("learning_rate", "prior")
            and value == 0
            or key in ("learning_rate", "gamma", "epsilon")
            and value > 1
        ):
            raise ValueError(f"Invalid {key}.")

    # Give equivalent numeric YAML spellings the same experiment identity.
    for section, keys in (
        (config["algorithm"], ("learning_rate", "gamma")),
        (policy, ("epsilon", "beta")),
        (uq, ("prior",)),
    ):
        for key in keys:
            if key in section:
                section[key] = float(section[key]) or 0.0

    rows = env["desc"]
    if (
        not isinstance(rows, list)
        or not rows
        or not all(isinstance(row, str) for row in rows)
    ):
        raise ValueError("desc must be a list of map rows.")
    if uq["enabled"]:
        cells = "".join(rows)
        indices = uq["transition"]
        if (
            not isinstance(indices, list)
            or len(indices) != 3
            or not all(
                type(i) is int and 0 <= i < limit
                for i, limit in zip(indices, (len(cells), 4, len(cells)))
            )
            or cells[indices[0]] in "HG"
        ):
            raise ValueError("Expected transition [active state, action, next state].")
    return config
