"""Run a configured online experiment and keep its results together."""

import csv
from datetime import datetime
from pathlib import Path

import torch
import yaml

from uqrl.algorithms.model_free.value_based.q_learning import TabularQLearning
from uqrl.collectors.step import StepCollector
from uqrl.envs import FrozenLakeEnv
from uqrl.evaluation.evaluator import Evaluator
from uqrl.evaluation.metrics import (
    cutoff_rate,
    mean_episode_length,
    mean_return,
    success_rate,
    truncation_rate,
)
from uqrl.policies.epsilon_greedy import EpsilonGreedyPolicy
from uqrl.policies.optimistic import OptimisticPolicy
from uqrl.trainers.online import OnlineTrainer
from uqrl.uncertainty.decomposition import entropy_decomposition
from uqrl.uncertainty.estimation import DirichletTransitionEstimator
from uqrl.utils.configuration import load_config

from .artifacts import save_plots, save_rollout
from .progress import save_learning_gif


class ExperimentManager:
    """Coordinate one reproducible CPU run of FrozenLake and tabular Q-learning.

    Parameters
    ----------
    yaml_path : str or Path
        Configuration file. Relative output paths resolve from its directory.
    """

    def __init__(self, yaml_path: str | Path) -> None:
        self.path = Path(yaml_path).resolve()
        self.config = load_config(self.path)

    def run(self, *, run_id: str | None = None, reuse: bool = False) -> Path:
        """Run an experiment and save the requested figures and media.

        Parameters
        ----------
        run_id : str, optional
            Stable directory name for orchestration, such as ``"seed_42"``.
            When omitted, a timestamped directory is created.
        reuse : bool, optional
            Allow a matching saved history to supply missing figures and
            media. By default an existing directory raises FileExistsError.
        """
        cfg = self.config
        if run_id is None:
            run_id = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        elif (
            not isinstance(run_id, str)
            or run_id in ("", ".", "..")
            or Path(run_id).name != run_id
        ):
            raise ValueError("run_id must be a non-empty directory name.")
        folder = self.path.parent / cfg["output_dir"] / cfg["name"] / run_id
        cached = folder.exists()
        if cached:
            if not reuse:
                raise FileExistsError(f"Run directory already exists: {folder}")
            saved = load_config(folder / "config.yaml")
            # Output switches may change after training, for example to add GIFs.
            if any(saved[key] != cfg[key] for key in cfg if key != "output"):
                raise ValueError(f"Saved configuration differs from requested run: {folder}")

        params = dict(cfg["environment"])
        params.pop("name")
        env = FrozenLakeEnv(**params)
        test_env = FrozenLakeEnv(**params)
        try:
            with torch.random.fork_rng(devices=[]):
                if cached:
                    history = torch.load(folder / "history.pt", weights_only=True)
                else:
                    folder.mkdir(parents=True)
                    (folder / "config.yaml").write_text(
                        yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8"
                    )
                    torch.default_generator.manual_seed(cfg["seed"])
                    history = self._run(folder, env, test_env)
                self._save_outputs(folder, test_env, history)
            return folder
        finally:
            env.close()
            test_env.close()

    def _run(
        self, folder: Path, env: FrozenLakeEnv, test_env: FrozenLakeEnv
    ) -> dict[str, torch.Tensor]:
        cfg = self.config
        training, evaluation = cfg["training"], cfg["evaluation"]
        uq = cfg["uncertainty"]
        states = env.nrow * env.ncol
        learner = TabularQLearning(
            in_keys=[
                "state",
                "action",
                ("next", "state"),
                ("next", "reward"),
                ("next", "terminated"),
            ],
            n_states=states,
            n_actions=4,
            learning_rate=cfg["algorithm"]["learning_rate"],
            gamma=cfg["algorithm"]["gamma"],
        )
        estimator = (
            DirichletTransitionEstimator(states, 4, prior=uq["prior"])
            if uq["enabled"]
            else None
        )
        settings = cfg["policy"]
        if settings["name"] == "optimistic":
            policy = OptimisticPolicy(
                learner.q_table,
                env.action_spec,
                estimator,
                beta=settings["beta"],
                bonus=settings["bonus"],
            )
        else:
            policy = EpsilonGreedyPolicy(
                learner.q_table, env.action_spec, settings["epsilon"]
            )
        # Evaluate what Q has learned without the training exploration bonus.
        greedy = EpsilonGreedyPolicy(learner.q_table, test_env.action_spec, epsilon=0)
        collector = StepCollector(env, policy, total_frames=training["total_frames"])
        collector.set_seed(cfg["seed"])
        trainer = OnlineTrainer(collector, learner, estimator=estimator)
        evaluator = Evaluator(test_env, greedy, max_steps=test_env.max_steps)

        rows, tables, posteriors = [], [], []
        while True:
            frame = collector.frames_collected
            # Reuse evaluation seeds across checkpoints without advancing training RNG.
            with torch.random.fork_rng(devices=[]):
                test_env.set_seed(cfg["seed"] + 1)
                torch.default_generator.manual_seed(cfg["seed"] + 1)
                results = evaluator.evaluate(evaluation["episodes"])
            row = {
                "frames": frame,
                "updates": learner.update_count,
                "success_rate": success_rate(results).item(),
                "mean_return": mean_return(results).item(),
                "mean_episode_length": mean_episode_length(results).item(),
                "truncation_rate": truncation_rate(results).item(),
                "cutoff_rate": cutoff_rate(results).item(),
            }
            tables.append(learner.q_table.clone())
            if estimator is not None:
                posteriors.append(estimator.alpha.clone())
                s, a, outcome = uq["transition"]
                alpha = estimator.alpha[s, a]
                row["visits"] = round((alpha - estimator.prior).sum().item())
                row["probability"] = (alpha[outcome] / alpha.sum()).item()
                for key, value in entropy_decomposition(alpha).items():
                    row[key] = value.item()
            rows.append(row)
            if frame == training["total_frames"]:
                break
            steps = min(evaluation["every_frames"], training["total_frames"] - frame)
            for _ in range(steps):
                trainer.step()

        with (folder / "metrics.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        history = {key: torch.tensor([row[key] for row in rows]) for key in rows[0]}
        history["q_table"] = torch.stack(tables)
        if posteriors:
            history["alpha"] = torch.stack(posteriors)
        torch.save(history, folder / "history.pt")
        return history

    def _save_outputs(
        self, folder: Path, test_env: FrozenLakeEnv, history: dict[str, torch.Tensor]
    ) -> None:
        """Render both fresh and cached runs from the same Q snapshots."""
        cfg = self.config
        output = cfg["output"]
        if output["plots"]:
            save_plots(folder, test_env, history, cfg["uncertainty"])
            if output["gif"] and not (folder / "plots" / "learning.gif").exists():
                save_learning_gif(folder, test_env, history, cfg["seed"] + 3)
        if not (output["images"] or output["gif"]):
            return
        greedy = EpsilonGreedyPolicy(history["q_table"][-1], test_env.action_spec, epsilon=0)
        test_env.set_seed(cfg["seed"] + 2)
        torch.default_generator.manual_seed(cfg["seed"] + 2)
        save_rollout(
            folder,
            test_env,
            greedy,
            test_env.max_steps,
            images=output["images"],
            gif=output["gif"],
        )
