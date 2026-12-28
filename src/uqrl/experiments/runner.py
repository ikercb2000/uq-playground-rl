"""Schedule independent configuration/seed pairs on CPU processes."""

import os
import signal
from collections.abc import Iterator
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from itertools import islice
from multiprocessing import get_context
from pathlib import Path

import torch

from .manager import ExperimentManager
from .results import config_id


def _init_worker() -> None:
    # The parent handles Ctrl+C. Finish the current run and its files cleanly.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    os.environ["MPLBACKEND"] = "Agg"
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def run_plan(runs: list[ExperimentManager], workers: int = 1) -> Iterator[Path]:
    """Yield completed folders, keeping at most one run in flight per worker."""
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be a positive integer.")
    if workers == 1 or len(runs) <= 1:
        for run in runs:
            yield run.run()
        return

    workers = min(workers, len(runs))
    remaining = iter(runs)
    # Spawn gives each worker a fresh PyTorch runtime, including on macOS.
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=get_context("spawn"), initializer=_init_worker
    ) as pool:
        pending = {pool.submit(run.run): run for run in islice(remaining, workers)}
        while pending:
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                run = pending.pop(future)
                try:
                    folder = future.result()
                except Exception as error:
                    cfg = run.config
                    error.add_note(f"Failed configuration {config_id(cfg)}, seed {cfg['seed']}")
                    raise
                yield folder
            for run in islice(remaining, len(done)):
                pending[pool.submit(run.run)] = run
