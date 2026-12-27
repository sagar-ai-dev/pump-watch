"""Download the SKAB recordings into ./data (about 5 MB, GPL-3.0)."""
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

COMMIT = "b2c0d46c2971dcbfe71e26087b6d231998bb91c2"
URL = f"https://codeload.github.com/waico/SKAB/zip/{COMMIT}"


def main(target="data"):
    raw = urllib.request.urlopen(URL, timeout=120).read()
    count = 0
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        for name in z.namelist():
            parts = name.split("/")
            # <repo>/data/<group>/<number>.csv
            if len(parts) == 4 and parts[1] == "data" and parts[3].endswith(".csv"):
                out = Path(target, parts[2], parts[3])
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(z.read(name))
                count += 1
    print(f"{count} recordings saved in {target}/")


if __name__ == "__main__":
    main(*sys.argv[1:])
