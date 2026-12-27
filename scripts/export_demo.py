"""Write the web page and its data as plain files, for hosting without Python."""
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pumpwatch.api import WEB, report
from pumpwatch.data import recordings

PICK = ["valve2/2", "valve2/0", "valve1/0", "valve1/6", "valve1/12", "other/9", "other/11"]


def main(target="demo"):
    items = dict(recordings("data", ("valve1", "valve2", "other")))
    for name in PICK:
        out = Path(target, "api", name + ".json")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report(name, items[name]), separators=(",", ":")))
    Path(target, "api", "recordings.json").write_text(
        json.dumps({"upload": False, "recordings": PICK}))
    shutil.copy(WEB / "index.html", Path(target, "index.html"))


if __name__ == "__main__":
    main(*sys.argv[1:])
