"""Fail if a detector's F1 or AUC moved by more than 0.02 from the saved results."""
import json
import sys
from pathlib import Path

old, new = (json.loads(Path(p).read_text()) for p in sys.argv[1:3])
bad = [f"{d} {k}: {old[d][k]} -> {new[d][k]}" for d in old for k in ("f1", "auc")
       if abs(old[d][k] - new[d][k]) > 0.02]
sys.exit("Results changed:\n" + "\n".join(bad) if bad else 0)
