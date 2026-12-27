"""Tests use made-up recordings, so they run without downloading anything."""
import numpy as np
import pandas as pd
import pytest

from pumpwatch.data import SENSORS


def recording(rows=1000, fault_at=None, seed=0, sensor="Volume Flow RateRMS", size=14.0):
    rng = np.random.default_rng(seed)
    centre = np.array([0.03, 0.04, 1.3, 0.2, 80, 26, 230, 32])
    noise = np.array([0.001, 0.001, 0.05, 0.05, 0.3, 0.1, 3, 0.4])
    # Sensors on one machine move together, so most of the movement is shared.
    load = rng.normal(size=(rows, 1))
    X = centre + noise * (0.9 * load + 0.44 * rng.normal(size=(rows, 8)))
    df = pd.DataFrame(X, columns=list(SENSORS))
    df.insert(0, "datetime", pd.date_range("2026-01-01", periods=rows, freq="s"))
    df["anomaly"] = 0
    if fault_at is not None:
        df.loc[fault_at : fault_at + 199, sensor] -= size * noise[list(SENSORS).index(sensor)]
        df.loc[fault_at : fault_at + 199, "anomaly"] = 1
    return df


@pytest.fixture
def data_dir(tmp_path):
    for g, group in enumerate(("valve1", "valve2", "other")):
        (tmp_path / group).mkdir()
        recording(fault_at=600, seed=g).to_csv(tmp_path / group / "0.csv", index=False, sep=";")
    return tmp_path
