"""Measure the detectors.

    python -m pumpwatch.evaluate --tune   choose settings on DEV
    python -m pumpwatch.evaluate          score the fixed settings on TEST
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from .data import DEV_GROUP, TEST_GROUPS, TRAIN_ROWS, recordings
from .detectors import DETECTORS
from .monitor import SETTINGS, Monitor

#: People stop trusting a monitor that is often wrong, so the settings are the
#: best F1 among those with at most this share of false alarm rows.
MAX_FALSE_ALARM = 0.15


def usable(items):
    """Drop recordings whose learning part already contains the fault."""
    return [(n, d) for n, d in items if d["anomaly"][:TRAIN_ROWS].sum() == 0]


def rates(pairs) -> dict:
    """Row-level results, pooled over recordings (the way SKAB reports them)."""
    p = np.concatenate([a for a, _ in pairs])
    y = np.concatenate([b for _, b in pairs]).astype(bool)
    tp, fp, fn, tn = (p & y).sum(), (p & ~y).sum(), (~p & y).sum(), (~p & ~y).sum()
    return {
        "f1": 2 * tp / max(2 * tp + fp + fn, 1),
        "false_alarm": fp / max(fp + tn, 1),
        "missed": fn / max(fn + tp, 1),
    }


def tune(items) -> dict:
    best = {}
    grid = [0.75, 1, 1.25, 1.5, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 30]
    for name in DETECTORS:
        for window in (1, 10, 30, 60):
            scored = []
            for _, df in items:
                m = Monitor(name, window, 1.0).fit(df.iloc[:TRAIN_ROWS])
                scored.append((m.score(df)[0][TRAIN_ROWS:], df["anomaly"].to_numpy()[TRAIN_ROWS:]))
            for k in grid:
                r = rates([(s > k, y) for s, y in scored])
                if r["false_alarm"] <= MAX_FALSE_ALARM and r["f1"] > best.get(name, (0,))[0]:
                    best[name] = (r["f1"], window, k, r["false_alarm"])
    return best


def evaluate(items, name) -> dict:
    pairs, aucs, delays, early, named = [], [], [], 0, []
    for rec, df in items:
        y = df["anomaly"].to_numpy()
        m = Monitor(name).fit(df.iloc[:TRAIN_ROWS])
        score, parts = m.score(df)
        pairs.append((score[TRAIN_ROWS:] > m.threshold, y[TRAIN_ROWS:]))
        aucs.append(roc_auc_score(y[TRAIN_ROWS:], score[TRAIN_ROWS:]))
        first, last = np.flatnonzero(y)[[0, -1]]
        alarms = m.alarms(score, parts, TRAIN_ROWS)
        early += any(a.start < first for a in alarms)
        hit = [a for a in alarms if first <= a.start <= last]
        if hit:
            delays.append(int(hit[0].start - first))
            named.append(hit[0].causes[0][0])
    return {
        **{k: round(float(v), 3) for k, v in rates(pairs).items()},
        "auc": round(float(np.mean(aucs)), 3),
        "recordings": len(items),
        "caught": len(delays),
        "median_delay_rows": float(np.median(delays)) if delays else None,
        "alarm_before_fault": int(early),
        "top_cause": {c: named.count(c) for c in sorted(set(named))},
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--data", default="data")
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--out", default="results.json")
    args = ap.parse_args()
    if args.tune:
        for name, (f1, window, k, far) in tune(usable(recordings(args.data, DEV_GROUP))).items():
            print(f"{name:14} window={window:<3} threshold={k:<5} F1={f1:.2f} false alarms={far:.1%}")
        return
    items = usable(recordings(args.data, TEST_GROUPS))
    results = {name: evaluate(items, name) for name in SETTINGS}
    Path(args.out).write_text(json.dumps(results, indent=2) + "\n")
    print(f"{'detector':14} {'F1':>5} {'false':>6} {'missed':>7} {'AUC':>5} {'caught':>7} {'delay':>6} {'early':>6}")
    for name, r in results.items():
        print(f"{name:14} {r['f1']:5.2f} {r['false_alarm']:6.1%} {r['missed']:7.1%} {r['auc']:5.2f} "
              f"{r['caught']:>3}/{r['recordings']:<3} {r['median_delay_rows']!s:>6} {r['alarm_before_fault']:>6}")


if __name__ == "__main__":
    main()
