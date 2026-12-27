"""Loading sensor recordings.

The recordings come from SKAB (Skoltech Anomaly Benchmark): a real water pump
test bench with eight sensors, sampled about once a second. Every recording
starts with healthy running; later a fault is provoked and labelled.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SENSORS = {
    "Accelerometer1RMS": "Vibration 1",
    "Accelerometer2RMS": "Vibration 2",
    "Current": "Motor current",
    "Pressure": "Pressure",
    "Temperature": "Motor temperature",
    "Thermocouple": "Water temperature",
    "Voltage": "Voltage",
    "Volume Flow RateRMS": "Flow rate",
}
UNITS = dict(zip(SENSORS, ["g", "g", "A", "bar", "°C", "°C", "V", "L/min"]))

#: Rows at the start of each recording used to learn "healthy". Same as SKAB.
TRAIN_ROWS = 400

#: Settings were chosen on DEV only. TEST was scored once they were fixed.
DEV_GROUP = "other"
TEST_GROUPS = ("valve1", "valve2")


def read_csv(source) -> pd.DataFrame:
    """Read one recording and check that it can be used."""
    df = pd.read_csv(source, sep=None, engine="python")
    missing = [c for c in SENSORS if c not in df.columns]
    if missing:
        raise ValueError("Missing sensor columns: " + ", ".join(missing))
    if "datetime" in df.columns:
        df["datetime"] = pd.to_datetime(df["datetime"])
        df = df.sort_values("datetime").reset_index(drop=True)
    values = df[list(SENSORS)].apply(pd.to_numeric, errors="coerce")
    if values.isna().all().any():
        raise ValueError("A sensor column has no numbers in it")
    # Carry the last known value forward only: the future is never used.
    df[list(SENSORS)] = values.ffill().bfill()
    return df


def recordings(root: str | Path, groups) -> list[tuple[str, pd.DataFrame]]:
    """All recordings of the given groups, in a stable order."""
    if isinstance(groups, str):
        groups = (groups,)
    out = []
    for group in groups:
        files = sorted(Path(root, group).glob("*.csv"), key=lambda p: int(p.stem))
        if not files:
            raise FileNotFoundError(
                f"No recordings in {Path(root, group)}. Run scripts/get_data.py first."
            )
        out += [(f"{group}/{f.stem}", read_csv(f)) for f in files]
    return out


def matrix(df: pd.DataFrame) -> np.ndarray:
    return df[list(SENSORS)].to_numpy(float)
