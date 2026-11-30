"""Hash the complete frozen confirmation package for archival and transport."""
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
LOCK_PATH=HERE/"HALF_AMPLITUDE_LOCK_SPLIT42.json"
OUTPUT=HERE/"HALF_AMPLITUDE_PACKAGE_MANIFEST.json"


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda:stream.read(4*1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    lock=json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    files=[]
    for path in sorted(HERE.rglob("*")):
        if not path.is_file() or path==OUTPUT or "__pycache__" in path.parts:
            continue
        files.append({"path":path.relative_to(HERE).as_posix(),
                      "bytes":path.stat().st_size,"sha256":sha(path)})
    manifest={
        "status":"PASS_complete_half_amplitude_package_manifest",
        "confirmation_namespace":42,
        "lock_commit":"c30594c27f4b6065323fa52475631f51e9a72ce9",
        "freeze_commit":"8b07906443178b54aea2def8b3b8ba5016a8da9d",
        "lock_sha256":sha(LOCK_PATH),
        "failed_namespace41_receipt_sha256":lock["prior_failed_namespace41_receipt_sha256"],
        "file_count_including_manifest":len(files)+1,
        "total_bytes_excluding_manifest":sum(x["bytes"] for x in files),
        "manifest_self_hash":"self hash is intentionally omitted; use the Git blob SHA for this file",
        "files":files,
    }
    OUTPUT.write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",
                      encoding="utf-8",newline="\n")
    print(json.dumps({k:manifest[k] for k in (
        "status","confirmation_namespace","lock_sha256","file_count_including_manifest",
        "total_bytes_excluding_manifest")},indent=2))


if __name__=="__main__":
    main()
