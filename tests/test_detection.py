import io

import numpy as np
import pytest
from conftest import recording

from pumpwatch.data import read_csv
from pumpwatch.detectors import DETECTORS, smooth
from pumpwatch.evaluate import rates
from pumpwatch.monitor import HOLD_ROWS, Monitor, check


@pytest.mark.parametrize("name", ["distance", "pca", "relationships"])
def test_finds_the_fault_and_names_the_sensor(name):
    _, _, _, alarms = check(recording(fault_at=600), name)
    assert alarms, "the fault was missed"
    assert 600 <= alarms[0].start <= 620
    named = [sensor for sensor, _ in alarms[0].causes]
    # PCA spreads the blame over sensors that move together, so it only has to
    # list the right sensor. The other two have to put it first.
    assert "Volume Flow RateRMS" in (named if name == "pca" else named[:1])


@pytest.mark.parametrize("name", DETECTORS)
def test_quiet_on_healthy_data(name):
    assert check(recording(seed=3), name)[3] == []


@pytest.mark.parametrize("name", DETECTORS)
def test_never_looks_ahead(name):
    """Scores up to row 700 must not change when later rows change."""
    a = recording(fault_at=600)
    b = a.copy()
    b.loc[700:, "Pressure"] = 99.0
    sa, sb = check(a, name)[1], check(b, name)[1]
    np.testing.assert_allclose(sa[:700], sb[:700])


def test_smooth_uses_past_rows_only():
    X = np.arange(6.0)[:, None]
    assert smooth(X, 3)[:, 0].tolist() == [0, 0.5, 1, 2, 3, 4]


def test_one_noisy_row_is_not_an_alarm():
    m = Monitor("distance").fit(recording().iloc[:400])
    score = np.zeros(100)
    parts = np.ones((100, 8))
    score[50 : 50 + HOLD_ROWS - 1] = 999
    assert m.alarms(score, parts) == []
    score[50 : 50 + HOLD_ROWS] = 999
    assert len(m.alarms(score, parts)) == 1


def test_constant_sensor_does_not_break_the_score():
    df = recording()
    df["Voltage"] = 230.0
    assert np.isfinite(check(df)[1]).all()


def test_gaps_are_filled_and_bad_files_refused():
    df = recording()
    df.loc[10:12, "Current"] = np.nan
    assert not read_csv(io.StringIO(df.to_csv(index=False)))["Current"].isna().any()
    with pytest.raises(ValueError, match="Missing sensor columns"):
        read_csv(io.StringIO("a,b\n1,2\n"))
    with pytest.raises(ValueError, match="more than 400 rows"):
        check(df.iloc[:300])


def test_rates_by_hand():
    p, y = np.array([1, 1, 0, 0], bool), np.array([1, 0, 1, 0])
    assert rates([(p, y)]) == {"f1": 0.5, "false_alarm": 0.5, "missed": 0.5}
