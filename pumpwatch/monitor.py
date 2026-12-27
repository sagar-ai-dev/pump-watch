"""Turns a detector into alarms: score, threshold, start and end, and causes."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .data import SENSORS, TRAIN_ROWS, matrix
from .detectors import DETECTORS, smooth

#: Best window (rows) and threshold per detector on the DEV recordings, from
#: `python -m pumpwatch.evaluate --tune`. A score of 1 is the 99th percentile
#: of healthy running.
SETTINGS: dict[str, tuple[int, float]] = {
    "distance": (10, 12.0),
    "pca": (10, 15.0),
    "relationships": (1, 5.0),
    "forest": (1, 1.25),
}
DEFAULT = "distance"

#: An alarm needs this many rows in a row above the threshold, so that one
#: noisy reading does not wake anybody up. It ends after as many rows below.
HOLD_ROWS = 5


@dataclass
class Alarm:
    start: int
    end: int
    peak: float
    causes: list[tuple[str, float]]


class Monitor:
    def __init__(self, detector=DEFAULT, window=None, threshold=None):
        if detector not in DETECTORS:
            raise ValueError(f"Unknown detector {detector!r}. Use one of {list(DETECTORS)}")
        default_window, default_threshold = SETTINGS[detector]
        self.name = detector
        self.window = default_window if window is None else window
        self.threshold = default_threshold if threshold is None else threshold
        self.detector = DETECTORS[detector]()

    def fit(self, healthy: pd.DataFrame) -> Monitor:
        if len(healthy) < self.window + 50:
            raise ValueError(f"Need at least {self.window + 50} healthy rows")
        # The first rows are averaged over a shorter window, so leave them out.
        X = smooth(matrix(healthy), self.window)[self.window:]
        self.detector.fit(X)
        raw = self.detector.contributions(X).sum(1)
        self.base = float(np.median(raw))
        self.scale = max(float(np.quantile(raw, 0.99)) - self.base, 1e-9)
        return self

    def score(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Score of every row, and how much each sensor added to it."""
        parts = self.detector.contributions(smooth(matrix(df), self.window))
        return (parts.sum(1) - self.base) / self.scale, parts

    def alarms(self, score: np.ndarray, parts: np.ndarray, start_at=0) -> list[Alarm]:
        found, run, quiet, begin = [], 0, 0, None
        for i in range(start_at, len(score)):
            above = score[i] > self.threshold
            run, quiet = (run + 1, 0) if above else (0, quiet + 1)
            if begin is None and run >= HOLD_ROWS:
                begin = i
            elif begin is not None and quiet >= HOLD_ROWS:
                found.append((begin, i - HOLD_ROWS))
                begin = None
        if begin is not None:
            found.append((begin, len(score) - 1))
        return [
            Alarm(a, b, float(score[a : b + 1].max()), causes(parts[a : b + 1]))
            for a, b in found
        ]


def causes(parts: np.ndarray, top=3) -> list[tuple[str, float]]:
    """The sensors that added most to the score, with their share of it."""
    mean = parts.mean(0)
    share = mean / max(mean.sum(), 1e-12)
    names = list(SENSORS)
    return [(names[i], float(share[i])) for i in np.argsort(-share)[:top]]


def check(df: pd.DataFrame, detector=DEFAULT, train_rows=TRAIN_ROWS):
    """Learn from the first rows of a recording and check the rest."""
    if len(df) <= train_rows:
        raise ValueError(f"Need more than {train_rows} rows: the first ones are for learning")
    monitor = Monitor(detector).fit(df.iloc[:train_rows])
    score, parts = monitor.score(df)
    return monitor, score, parts, monitor.alarms(score, parts, start_at=train_rows)
