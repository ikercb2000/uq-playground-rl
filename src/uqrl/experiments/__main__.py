"""Run an experiment with python -m uqrl.experiments CONFIG.yaml."""

from argparse import ArgumentParser

from .manager import ExperimentManager


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("config", help="Path to the experiment YAML")
    args = parser.parse_args()
    print(ExperimentManager(args.config).run())


if __name__ == "__main__":
    main()
