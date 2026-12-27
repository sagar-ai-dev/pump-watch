"""MCP server: lets an AI assistant investigate the pump with real tools.

The assistant never does the detection itself. It asks these tools, which run
the same code as the web page, and then explains the result in words.

    python -m pumpwatch.mcp_server
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer

from . import store
from .data import SENSORS, TRAIN_ROWS, UNITS, recordings
from .monitor import DEFAULT, check

DB = os.environ.get("PUMPWATCH_DB", "pumpwatch.db")
DATA = os.environ.get("PUMPWATCH_DATA", "data")

server = MCPServer(
    "pump-watch",
    instructions=(
        "Sensor recordings from a water pump. Start with list_recordings, then check_recording. "
        "Use sensor_change or query_readings to support any explanation with numbers. "
        "An alarm names the sensors that changed most. That is not proof of the cause, "
        "so say what is measured and what is only a guess."
    ),
)


@lru_cache
def _load():
    return dict(recordings(DATA, store.GROUPS))


def _get(recording: str):
    if recording not in _load():
        raise ValueError(f"No recording called {recording!r}. Call list_recordings first.")
    return _load()[recording]


@server.tool()
def list_recordings() -> list[dict[str, Any]]:
    """List the recordings with their length and start time."""
    return [{"recording": n, "rows": len(d), "start": str(d["datetime"].iloc[0])}
            for n, d in _load().items()]


@server.tool()
def check_recording(recording: str) -> dict[str, Any]:
    """Run the fault detector. Returns each alarm with its rows, its strength
    and the sensors that changed most."""
    df = _get(recording)
    monitor, _, _, alarms = check(df, DEFAULT)
    return {
        "recording": recording,
        "learned_from_rows": [0, TRAIN_ROWS - 1],
        "alarm_threshold": monitor.threshold,
        "alarms": [
            {"first_row": a.start, "last_row": a.end,
             "start_time": str(df["datetime"].iloc[a.start]),
             "peak_score": round(a.peak, 1),
             "sensors": [{"sensor": store.COLUMNS[s], "share_of_score": round(p, 2)}
                         for s, p in a.causes]}
            for a in alarms
        ],
    }


@server.tool()
def sensor_change(recording: str, first_row: int, last_row: int) -> list[dict[str, Any]]:
    """Compare every sensor in a range of rows with its healthy average."""
    df = _get(recording)
    if not 0 <= first_row <= last_row < len(df):
        raise ValueError(f"Rows must be between 0 and {len(df) - 1}, first before last")
    healthy, part = df.iloc[:TRAIN_ROWS], df.iloc[first_row : last_row + 1]
    return [
        {"sensor": store.COLUMNS[c], "unit": UNITS[c],
         "healthy_average": round(float(healthy[c].mean()), 4),
         "range_average": round(float(part[c].mean()), 4)}
        for c in SENSORS
    ]


@server.tool()
def query_readings(sql: str) -> dict[str, Any]:
    """Run one read-only SQL SELECT (SQLite) on the table
    readings(recording, row, time, vibration_1, vibration_2, motor_current,
    pressure, motor_temperature, water_temperature, voltage, flow_rate).
    Returns at most 200 rows."""
    if not Path(DB).exists():
        store.build(DATA, DB)
    return store.query(DB, sql)


if __name__ == "__main__":
    server.run()
