"""Low-frequency progress display owned by the sweep's parent process."""

import os
import sys
from collections import Counter
from shutil import get_terminal_size
from time import monotonic

from .results import config_id


def _duration(seconds):
    hours, remainder = divmod(int(seconds), 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02}:{minutes:02}:{seconds:02}"


def _bar(fraction, width):
    filled = int(fraction * width)
    return "[" + "#" * filled + "-" * (width - filled) + f"] {int(100 * fraction):3}%"


class SweepProgress:
    """Track seed completions by configuration, even when workers finish out of order."""

    def __init__(self, runs):
        self.live = sys.stdout.isatty() and os.environ.get("TERM") != "dumb"
        self.keys = [config_id(run.config) for run in runs]
        self.totals = Counter(self.keys)
        self.done = Counter()
        self.completed = 0
        self.finished_groups = 0
        self.started = {}
        self.active = {}
        self.labels = {}
        self.budgets = {}
        for key, run in zip(self.keys, runs):
            if key in self.labels:
                continue
            cfg = run.config
            policy = cfg["policy"]
            label = (f"#{len(self.labels) + 1} {policy.get('bonus', 'epsilon_greedy')} "
                     f"lr={cfg['algorithm']['learning_rate']:g} eps={policy['epsilon']:g}")
            if "beta" in policy:
                label += f" beta={policy['beta']:g}"
            self.labels[key] = label
            self.budgets[key] = cfg["training"]["total_frames"]
        self.start_time = monotonic()
        self.next_refresh = 0
        self.lines = 0

    def start(self, index):
        key = self.keys[index]
        self.started.setdefault(key, monotonic())
        self.active[index] = 0

    def checkpoint(self, index, frame):
        self.active[index] = frame
        self.refresh()

    def _clear(self):
        if self.lines:
            sys.stdout.write(f"\x1b[{self.lines}A\r\x1b[J")
            self.lines = 0

    def _overall(self, now):
        elapsed = now - self.start_time
        count, total = self.completed, len(self.keys)
        eta = _duration(elapsed * (total - count) / count) if count else "--:--:--"
        return (f"[{count}/{total}] {_bar(count / total, 12)} "
                f"{self.finished_groups}/{len(self.totals)} configs  "
                f"{_duration(elapsed)}  ETA {eta}")

    def refresh(self, counters=None):
        now = monotonic()
        if not self.live or now < self.next_refresh:
            return
        self.next_refresh = now + 1
        partial = Counter()
        for index, frame in self.active.items():
            if counters is not None:
                frame = counters[index]
            partial[self.keys[index]] += frame
        # A later variant can supply additional seeds for a previous group.
        for key in self.started:
            partial.setdefault(key, 0)
        lines = [self._overall(now)]
        for key, frames in partial.items():
            done, total = self.done[key], self.totals[key]
            fraction = (done + frames / self.budgets[key]) / total
            # A final evaluation may still have plots and files left to save.
            lines.append(f"{self.labels[key]}  {_bar(min(fraction, 0.99), 10)} "
                         f"{done}/{total} seeds  {_duration(now - self.started[key])}")
        self._clear()
        columns, rows = get_terminal_size()
        visible = lines[:max(1, rows - 2)]
        print("\n".join(line[:columns - 1] for line in visible), flush=True)
        self.lines = len(visible)

    def finish(self, index, folder):
        now = monotonic()
        key = self.keys[index]
        del self.active[index]
        self.completed += 1
        self.done[key] += 1
        done, total = self.done[key], self.totals[key]
        summary = (f"{self.labels[key]}  {done}/{total} seeds  "
                   f"{_duration(now - self.started[key])}")
        if done == total:
            self.finished_groups += 1
            del self.started[key]
        if not self.live:
            print(f"{self._overall(now)}  {summary}  {folder}", flush=True)
        elif done == total:
            self._clear()
            print(f"Done  {summary}", flush=True)
            self.next_refresh = 0

    def close(self):
        self._clear()
        if self.live:
            print(self._overall(monotonic()), flush=True)
