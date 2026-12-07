"""Build and verify the self-contained D-drive handoff ZIP."""
from pathlib import Path
import hashlib
import os
import tempfile
import zipfile

HERE=Path(__file__).resolve().parent
TARGET=HERE.with_suffix(".zip")
CHECKSUM=TARGET.with_suffix(TARGET.suffix+".sha256")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    files=sorted(p for p in HERE.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    expected={p.relative_to(HERE).as_posix():p.read_bytes() for p in files}
    with tempfile.TemporaryDirectory(prefix="w5_package_",dir=HERE.parent) as temp:
        candidate=Path(temp)/TARGET.name
        with zipfile.ZipFile(candidate,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=9) as archive:
            for name,data in expected.items():
                archive.writestr(zipfile.ZipInfo(name, date_time=(2026,12,7,0,0,0)),
                                 data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
        with zipfile.ZipFile(candidate) as archive:
            assert archive.testzip() is None
            assert set(archive.namelist())==set(expected)
            for name,data in expected.items():
                assert sha(archive.read(name))==sha(data),name
        os.replace(candidate,TARGET)
    CHECKSUM.write_text(f"{sha(TARGET.read_bytes())}  {TARGET.name}\n",encoding="ascii")
    print(f"Verified {len(expected)} files, {TARGET.stat().st_size} bytes, SHA-256 {sha(TARGET.read_bytes())}")


if __name__=="__main__": main()
