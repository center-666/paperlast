"""Create a deterministic ZIP, SHA-256 manifest and verify every member."""
from pathlib import Path
import hashlib
import json
import zipfile

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
ARCHIVE = PARENT / (HERE.name + ".zip")
SHA_FILE = PARENT / (HERE.name + ".zip.sha256")
MANIFEST = HERE / "SHA256SUMS.txt"
RECORD = HERE / "package_verification.json"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    files = sorted(p for p in HERE.rglob("*") if p.is_file()
                   and "__pycache__" not in p.relative_to(HERE).parts
                   and p not in (MANIFEST, RECORD))
    record = {
        "files_hashed": len(files) + 1,
        "manifest_scope": "All archived files except the manifest itself; bytecode caches are excluded.",
        "zip_verification": "Every member is checked against its SHA-256 and ZIP CRC.",
    }
    RECORD.write_text(json.dumps(record, indent=2) + "\n", encoding="utf8", newline="\n")
    lines = [f"{sha(path.read_bytes())}  {path.relative_to(HERE).as_posix()}"
             for path in files]
    lines.append(f"{sha(RECORD.read_bytes())}  {RECORD.relative_to(HERE).as_posix()}")
    MANIFEST.write_text("\n".join(lines) + "\n", encoding="utf8", newline="\n")

    with zipfile.ZipFile(ARCHIVE, "w", allowZip64=True) as output:
        for path in sorted([*files, RECORD, MANIFEST]):
            info = zipfile.ZipInfo(
                path.relative_to(PARENT).as_posix(), date_time=(2026, 12, 12, 0, 0, 0))
            info.compress_type = zipfile.ZIP_STORED if path.suffix == ".gz" else zipfile.ZIP_DEFLATED
            output.writestr(info, path.read_bytes(), compress_type=info.compress_type,
                            compresslevel=9)

    with zipfile.ZipFile(ARCHIVE) as packaged:
        if packaged.testzip() is not None:
            raise RuntimeError("ZIP CRC check failed")
        names = set(packaged.namelist())
        for line in MANIFEST.read_text(encoding="utf8").splitlines():
            expected, relative = line.split("  ", 1)
            member = f"{HERE.name}/{relative}"
            if member not in names or sha(packaged.read(member)) != expected:
                raise RuntimeError(f"Packaged SHA-256 check failed: {relative}")
    digest = sha(ARCHIVE.read_bytes())
    SHA_FILE.write_text(f"{digest}  {ARCHIVE.name}\n", encoding="ascii", newline="\n")
    print(json.dumps({
        "files": len(MANIFEST.read_text(encoding="utf8").splitlines()),
        "archive_bytes": ARCHIVE.stat().st_size,
        "archive_sha256": digest,
        "zip_crc": "passed",
        "member_hashes": "passed",
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
