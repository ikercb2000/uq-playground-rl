"""Schedule independent configuration/seed pairs on CPU processes."""

import os
import signal
from collections import Counter, defaultdict
from collections.abc import Iterator
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from itertools import islice
from multiprocessing import get_context
from pathlib import Path

import torch

from .artifacts import save_mean_plots
from .manager import ExperimentManager
from .results import config_id, run_folder
from .terminal import SweepProgress

_frames = None


def _init_worker(frames) -> None:
    global _frames
    _frames = frames
    # The parent handles Ctrl+C. Finish the current run and its files cleanly.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    os.environ["MPLBACKEND"] = "Agg"
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def _run_one(index, run):
    if _frames is None:
        return run.run(defer_mean=True)

    def report(frame):
        _frames[index] = frame

    return run.run(on_checkpoint=report, defer_mean=True)


def run_plan(
    runs: list[ExperimentManager], workers: int = 1, *, progress: SweepProgress | None = None
) -> Iterator[Path]:
    """Yield completed folders, keeping at most one run in flight per worker."""
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be a positive integer.")
    live = progress is not None and progress.live
    targets = [
        run_folder((run.path.parent / run.config["output_dir"]).resolve(), run.config).parent
        if run.config["output"]["plots"] == "mean" else None
        for run in runs
    ]
    counts = Counter(targets)
    completed = defaultdict(dict)

    def finish(index, folder):
        target = targets[index]
        if target is not None:
            cfg = runs[index].config
            completed[target][cfg["seed"]] = folder
            counts[target] -= 1
            if not counts[target]:
                save_mean_plots(target, completed.pop(target), cfg)
        if progress:
            progress.finish(index, folder)

    if workers == 1 or len(runs) <= 1:
        for index, run in enumerate(runs):
            if progress:
                progress.start(index)
                progress.refresh()
            if live:
                folder = run.run(on_checkpoint=lambda frame: progress.checkpoint(index, frame),
                                 defer_mean=True)
            else:
                folder = run.run(defer_mean=True)
            finish(index, folder)
            yield folder
        return

    workers = min(workers, len(runs))
    remaining = iter(enumerate(runs))
    context = get_context("spawn")
    # One shared counter per run. No messages or terminal writes from workers.
    frames = context.Array("q", len(runs)) if live else None
    # Spawn gives each worker a fresh PyTorch runtime, including on macOS.
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=context, initializer=_init_worker, initargs=(frames,)
    ) as pool:
        pending = {}
        while True:
            for index, run in islice(remaining, workers - len(pending)):
                pending[pool.submit(_run_one, index, run)] = index
                if progress:
                    progress.start(index)
            if not pending:
                break
            if live:
                progress.refresh(frames)
            done, _ = wait(pending, timeout=1 if live else None, return_when=FIRST_COMPLETED)
            for future in done:
                index = pending.pop(future)
                try:
                    folder = future.result()
                except Exception as error:
                    cfg = runs[index].config
                    error.add_note(f"Failed configuration {config_id(cfg)}, seed {cfg['seed']}")
                    raise
                finish(index, folder)
                yield folder
