"""Web page and JSON API."""
from __future__ import annotations

import io
import os
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse

from .data import SENSORS, TRAIN_ROWS, UNITS, read_csv, recordings
from .monitor import SETTINGS, check
from .store import GROUPS

WEB = Path(__file__).resolve().parent.parent / "web"
MAX_UPLOAD = 5_000_000

app = FastAPI(title="Pump Watch", description="Fault detection on pump sensor data")


@lru_cache
def load() -> dict:
    return dict(recordings(os.environ.get("PUMPWATCH_DATA", "data"), GROUPS))


def report(name, df, detector="distance") -> dict:
    """Everything the page draws for one recording."""
    monitor, score, _, alarms = check(df, detector)
    fault = None
    if "anomaly" in df and df["anomaly"].any():
        rows = df.index[df["anomaly"] == 1]
        fault = [int(rows[0]), int(rows[-1])]
    return {
        "name": name,
        "detector": detector,
        "train_rows": TRAIN_ROWS,
        "threshold": monitor.threshold,
        "score": [round(float(s), 2) for s in score],
        "sensors": [
            {"id": c, "label": SENSORS[c], "unit": UNITS[c],
             "values": [float(f"{v:.4g}") for v in df[c]]}
            for c in SENSORS
        ],
        "alarms": [
            {"start": a.start, "end": a.end, "peak": round(a.peak, 1),
             "causes": [{"sensor": SENSORS[s], "share": round(p, 3)} for s, p in a.causes]}
            for a in alarms
        ],
        "fault": fault,
    }


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/api/recordings.json")
def index():
    return {"upload": True, "recordings": list(load())}


@app.get("/api/{group}/{number}.json")
def one(group: str, number: str, detector: str = "distance"):
    name = f"{group}/{number}"
    if name not in load():
        raise HTTPException(404, f"No recording called {name}")
    if detector not in SETTINGS:
        raise HTTPException(422, f"Unknown detector. Use one of {list(SETTINGS)}")
    return report(name, load()[name], detector)


@app.post("/api/check")
def upload(file: UploadFile, detector: str = "distance"):
    """Check your own CSV. Its first 400 rows must be healthy running."""
    if detector not in SETTINGS:
        raise HTTPException(422, f"Unknown detector. Use one of {list(SETTINGS)}")
    raw = file.file.read(MAX_UPLOAD + 1)
    if len(raw) > MAX_UPLOAD:
        raise HTTPException(413, "The file is larger than 5 MB")
    try:
        return report(file.filename, read_csv(io.BytesIO(raw)), detector)
    except Exception as e:  # any unreadable file is the sender's problem, not a crash
        raise HTTPException(422, f"Could not check this file: {e}") from e


@app.get("/")
def page():
    return FileResponse(WEB / "index.html")
