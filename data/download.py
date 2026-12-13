"""Download the raw data from CLARIN.SI (CC BY-SA 4.0) into data/raw/ and verify MD5 checksums.

  SentiNews 1.0      http://hdl.handle.net/11356/1110  -> data/raw/sentinews/SentiNews_document-level.txt
  AutoSentiNews 1.0  http://hdl.handle.net/11356/1109  -> data/raw/autosentinews/AutoSentiNews_document-level_0{1..5}.txt

Run from source/:  python -m data.download      (~260 MB download, ~690 MB unpacked; skips files that already verify)
"""
import hashlib
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import config

BASE = "https://www.clarin.si/repository/xmlui/bitstream/handle/11356"
SENTINEWS_URL = f"{BASE}/1110/SentiNews_document-level.txt?sequence=25&isAllowed=y"
AUTOSENTINEWS_URL = f"{BASE}/1109/AutoSentiNews.zip?sequence=8&isAllowed=y"

# MD5 of the files used for every result in the report.
MD5 = {
    "sentinews/SentiNews_document-level.txt": "39ed9d81a670de23da9089f8bbecbb6c",
    "autosentinews/AutoSentiNews_document-level_01.txt": "cddbaad6f97bf6b712376adf0626610f",
    "autosentinews/AutoSentiNews_document-level_02.txt": "1d45c67899788cfd8b916387e952d212",
    "autosentinews/AutoSentiNews_document-level_03.txt": "0287d00ca11c9d88e95fd53310f4a0e6",
    "autosentinews/AutoSentiNews_document-level_04.txt": "efde5fecc6374a65732c4b269e8888d6",
    "autosentinews/AutoSentiNews_document-level_05.txt": "b04aaefc376a7274341f9118fa7303cc",
}


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ok(rel: str) -> bool:
    p = config.RAW_DIR / rel
    return p.exists() and md5(p) == MD5[rel]


def fetch(url: str, dest: Path) -> None:
    print(f"  downloading {url.split('?')[0]}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url) as r, open(dest, "wb") as f:
        shutil.copyfileobj(r, f)


def main() -> None:
    rel = "sentinews/SentiNews_document-level.txt"
    if not ok(rel):
        fetch(SENTINEWS_URL, config.RAW_DIR / rel)

    auto = [k for k in MD5 if k.startswith("autosentinews/")]
    if not all(ok(k) for k in auto):
        with tempfile.TemporaryDirectory() as tmp:
            zpath = Path(tmp) / "AutoSentiNews.zip"
            fetch(AUTOSENTINEWS_URL, zpath)
            out = config.RAW_DIR / "autosentinews"
            out.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(zpath) as z:
                for info in z.infolist():
                    name = Path(info.filename).name
                    if name.startswith("AutoSentiNews_document-level_") and name.endswith(".txt"):
                        with z.open(info) as src, open(out / name, "wb") as dst:
                            shutil.copyfileobj(src, dst)

    bad = [k for k in MD5 if not ok(k)]
    for k in MD5:
        print(f"  {'OK ' if k not in bad else 'BAD'} data/raw/{k}")
    if bad:
        raise SystemExit("Checksum mismatch: the files differ from the ones used in the report.")
    print("Raw data ready.")


if __name__ == "__main__":
    main()
