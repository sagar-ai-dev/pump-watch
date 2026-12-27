"""SQLite store for the readings, with a read-only door for the AI assistant."""
from __future__ import annotations

import sqlite3
import time
from pathlib import Path

from .data import SENSORS, recordings

COLUMNS = {
    "Accelerometer1RMS": "vibration_1",
    "Accelerometer2RMS": "vibration_2",
    "Current": "motor_current",
    "Pressure": "pressure",
    "Temperature": "motor_temperature",
    "Thermocouple": "water_temperature",
    "Voltage": "voltage",
    "Volume Flow RateRMS": "flow_rate",
}
GROUPS = ("valve1", "valve2", "other")


def build(data_dir="data", db="pumpwatch.db") -> int:
    """Load every recording. The fault labels are left out on purpose, so that
    nobody who queries the database, person or model, can read the answer."""
    Path(db).unlink(missing_ok=True)
    con = sqlite3.connect(db)
    cols = ", ".join(f"{c} REAL" for c in COLUMNS.values())
    con.execute(f"CREATE TABLE readings (recording TEXT, row INTEGER, time TEXT, {cols}, "
                "PRIMARY KEY (recording, row))")
    items = recordings(data_dir, GROUPS)
    for name, df in items:
        t = df[list(SENSORS)].rename(columns=COLUMNS)
        t.insert(0, "time", df["datetime"].astype(str))
        t.insert(0, "row", range(len(t)))
        t.insert(0, "recording", name)
        t.to_sql("readings", con, if_exists="append", index=False)
    con.commit()
    con.close()
    return len(items)


def query(db, sql: str, max_rows=200, seconds=5.0) -> dict:
    """Run one SELECT. The file is opened read-only, only reads are allowed,
    and long queries are stopped."""
    con = sqlite3.connect(f"{Path(db).resolve().as_uri()}?mode=ro", uri=True)
    allowed = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION,
               sqlite3.SQLITE_RECURSIVE}
    con.set_authorizer(lambda action, *_: sqlite3.SQLITE_OK if action in allowed
                       else sqlite3.SQLITE_DENY)
    stop = time.monotonic() + seconds
    con.set_progress_handler(lambda: time.monotonic() > stop, 10_000)
    try:
        cur = con.execute(sql)
        rows = cur.fetchmany(max_rows + 1)
        return {
            "columns": [c[0] for c in cur.description or []],
            "rows": [list(r) for r in rows[:max_rows]],
            "truncated": len(rows) > max_rows,
        }
    except sqlite3.Error as e:
        raise ValueError(f"Query refused: {e}") from e
    finally:
        con.close()


if __name__ == "__main__":
    print(build(), "recordings loaded")
