# Pump Watch: find faults in machine sensor data

[![CI](https://github.com/sagar-ai-dev/pump-watch/actions/workflows/ci.yml/badge.svg)](https://github.com/sagar-ai-dev/pump-watch/actions/workflows/ci.yml)

Pump Watch learns what healthy running looks like from eight sensors on a water pump. It raises an alarm when the pump behaves differently, and names the sensors that changed most. It needs no examples of faults to learn from.

It has a web page, a JSON API, and an MCP server, so an AI assistant can investigate an alarm by calling real tools.

**[Try the live demo](https://sagar-ai-dev.github.io/pump-watch/)**

![Pump Watch showing an alarm on one recording](docs/screenshot.png)

## Results

Measured on 20 recordings that were not used to choose any setting. In each one, a valve is slowly closed on a real pump.

| Detector | F1 | False alarms | Missed | AUC | Faults caught | Median delay |
|---|---|---|---|---|---|---|
| Distance from normal (used in the app) | 0.73 | 2% | 42% | 0.86 | 15 of 20 | 62 s |
| PCA residual | 0.65 | 8% | 49% | 0.83 | 13 of 20 | 62 s |
| Sensor relationships (ridge regression) | 0.59 | 17% | 52% | 0.75 | 11 of 20 | 62 s |
| Isolation Forest | 0.24 | 5% | 86% | 0.72 | 5 of 20 | 80 s |

"False alarms" and "Missed" are shares of single rows (one row is about one second). A fault counts as caught only if an alarm starts while the fault is happening.

What the comparison showed:

- **The simplest method won.** On the 13 development recordings PCA was best (F1 0.75). On the 20 test recordings the plain distance from normal did better, so the app uses it. That choice was made after seeing the test results, so expect slightly worse than 0.73 on a new machine.
- **Relationships between sensors helped less than expected.** Slow temperature drift breaks those relationships even when the pump is healthy, and that caused most of its false alarms.
- **One in four faults is still missed.** This is a monitor to help a technician, not a safety system.

These numbers cannot be compared directly with the public SKAB leaderboard, which uses a different set of recordings.

## Run it

```bash
pip install -r requirements.txt
python scripts/get_data.py          # downloads the recordings, about 5 MB
uvicorn pumpwatch.api:app           # open http://localhost:8000
```

Or with Docker:

```bash
docker build -t pump-watch . && docker run -p 8000:8000 pump-watch
```

You can upload your own CSV with the same eight columns. Its first 400 rows must be healthy running.

## Connect an AI assistant

The MCP server gives an assistant four tools: `list_recordings`, `check_recording`, `sensor_change` and `query_readings` (read-only SQL). Example settings for an MCP client:

```json
{
  "mcpServers": {
    "pump-watch": {
      "command": "python",
      "args": ["-m", "pumpwatch.mcp_server"],
      "env": {
        "PYTHONPATH": "/path/to/pump-watch",
        "PUMPWATCH_DATA": "/path/to/pump-watch/data",
        "PUMPWATCH_DB": "/path/to/pump-watch/pumpwatch.db"
      }
    }
  }
}
```

Then ask: "What went wrong in recording valve2/2, and when?"

The detection is always done by the Python code. The assistant only calls it and explains the result. The database does not contain the fault labels, so the assistant cannot look up the answer. The tools are tested through the MCP protocol. How well a given language model uses them has not been measured.

## How it works

1. **Learn** (`pumpwatch/detectors.py`): the first 400 rows of a recording set the healthy average and spread of every sensor.
2. **Score** (`pumpwatch/monitor.py`): each new row gets a score from the last 10 rows. Future rows are never used, and a test checks this.
3. **Alarm**: five rows in a row above the threshold start an alarm.
4. **Explain**: the score is a sum over sensors, so each alarm can say which sensors it came from. That shows what changed, not what caused it.
5. **Evaluate** (`pumpwatch/evaluate.py`): settings are chosen on one group of recordings and scored on another. CI runs the evaluation again and fails if the results move.

```bash
python -m pumpwatch.evaluate --tune   # choose settings on the development recordings
python -m pumpwatch.evaluate          # score them on the test recordings
pip install -r requirements-dev.txt && pytest
```

## Limits

- Tested on one pump test bench. Another machine needs its own healthy data and its own threshold.
- It learns once. A machine that changes slowly with the seasons would need regular relearning.
- There is no login. Do not put it on the public internet with private data.

## Data and licence

Data: [SKAB, Skoltech Anomaly Benchmark](https://github.com/waico/SKAB) by Iurii Katser and Vyacheslav Kozitsin, GPL-3.0. This project uses the same licence.

## Author

Sagar Lal, Verona. [Portfolio](https://sagar-ai-dev.github.io/) · [LinkedIn](https://www.linkedin.com/in/sagar-lal007)
