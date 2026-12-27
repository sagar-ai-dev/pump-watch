import asyncio
import importlib

import pytest
from conftest import recording
from fastapi.testclient import TestClient

from pumpwatch import store


@pytest.fixture
def client(data_dir, monkeypatch):
    monkeypatch.setenv("PUMPWATCH_DATA", str(data_dir))
    from pumpwatch import api
    api.load.cache_clear()
    yield TestClient(api.app)
    api.load.cache_clear()


def test_api(client):
    assert client.get("/").status_code == 200
    assert "valve1/0" in client.get("/api/recordings.json").json()["recordings"]
    r = client.get("/api/valve1/0.json").json()
    assert r["fault"] == [600, 799] and r["alarms"][0]["causes"][0]["sensor"] == "Flow rate"
    assert client.get("/api/valve1/99.json").status_code == 404
    assert client.get("/api/valve1/0.json?detector=magic").status_code == 422


def test_upload(client):
    good = recording(fault_at=600).drop(columns="anomaly").to_csv(index=False)
    r = client.post("/api/check", files={"file": ("mine.csv", good)})
    assert r.status_code == 200 and r.json()["alarms"] and r.json()["fault"] is None
    for bad in (b"", b"hello", b"\x00\xff\x00", b"a,b\n1,2\n"):
        assert client.post("/api/check", files={"file": ("x.csv", bad)}).status_code == 422


def test_database_is_read_only_and_hides_the_labels(data_dir, tmp_path):
    db = tmp_path / "t.db"
    assert store.build(data_dir, db) == 3
    out = store.query(db, "SELECT recording, count(*) FROM readings GROUP BY 1 ORDER BY 1")
    assert out["rows"][0] == ["other/0", 1000]
    assert "anomaly" not in store.query(db, "SELECT * FROM readings")["columns"]
    assert store.query(db, "SELECT * FROM readings")["truncated"]
    for sql in ("DELETE FROM readings", "DROP TABLE readings", "PRAGMA writable_schema=1",
                "ATTACH 'x.db' AS x", "SELECT 1; SELECT 2", "nonsense"):
        with pytest.raises(ValueError):
            store.query(db, sql)
    endless = "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i+1 FROM n) SELECT count(*) FROM n"
    with pytest.raises(ValueError, match="refused"):
        store.query(db, endless, seconds=0.2)
    assert store.query(db, "SELECT count(*) FROM readings")["rows"] == [[3000]]


def test_assistant_can_investigate_a_fault(data_dir, tmp_path, monkeypatch):
    """Follow the path an AI assistant would take, through the real protocol."""
    monkeypatch.setenv("PUMPWATCH_DATA", str(data_dir))
    monkeypatch.setenv("PUMPWATCH_DB", str(tmp_path / "m.db"))
    from mcp import Client

    from pumpwatch import mcp_server
    srv = importlib.reload(mcp_server)

    async def go():
        async with Client(srv.server) as c:
            assert {t.name for t in (await c.list_tools()).tools} == {
                "list_recordings", "check_recording", "sensor_change", "query_readings"}
            found = (await c.call_tool("check_recording", {"recording": "valve1/0"})).structured_content
            alarm = found["alarms"][0]
            assert alarm["sensors"][0]["sensor"] == "flow_rate"
            change = (await c.call_tool("sensor_change", {
                "recording": "valve1/0", "first_row": alarm["first_row"],
                "last_row": alarm["last_row"]})).structured_content["result"]
            flow = next(s for s in change if s["sensor"] == "flow_rate")
            assert flow["range_average"] < flow["healthy_average"] - 2
            sql = "SELECT count(*) FROM readings WHERE recording='valve1/0' AND flow_rate < 30.4"
            assert (await c.call_tool("query_readings", {"sql": sql})).structured_content["rows"][0][0] > 100
            assert (await c.call_tool("check_recording", {"recording": "nope"})).is_error
            assert (await c.call_tool("query_readings", {"sql": "DROP TABLE readings"})).is_error

    asyncio.run(go())
