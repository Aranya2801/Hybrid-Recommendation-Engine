"""Download MovieLens from GroupLens into data/.

MovieLens can't be redistributed, which is why it isn't in the repo.

    python scripts/download_data.py              # both
    python scripts/download_data.py ml-100k
"""

import hashlib
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
SOURCES = {
    "ml-100k": "https://files.grouplens.org/datasets/movielens/ml-100k.zip",
    "ml-latest-small": "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip",
}
# u.data never changes, so it's a cheap sanity check
ML100K_UDATA_SHA1 = "3d12bc07346b98059a31aeed4b66752e83d8d372"


def fetch(name):
    target = DATA / name
    if target.exists() and any(target.iterdir()):
        print(f"{name}: already in {target}")
        return
    url = SOURCES[name]
    print(f"{name}: downloading {url}")
    with urllib.request.urlopen(url, timeout=120) as r:
        blob = r.read()
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        z.extractall(DATA)
    if name == "ml-100k":
        h = hashlib.sha1((target / "u.data").read_bytes()).hexdigest()
        if h != ML100K_UDATA_SHA1:
            print(f"warning: u.data sha1 {h} doesn't match the expected one")
    print(f"{name}: done -> {target}")


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    for n in sys.argv[1:] or list(SOURCES):
        fetch(n)
