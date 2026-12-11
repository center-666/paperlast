"""Archive this study and verify its file manifest against every ZIP member."""
from pathlib import Path
import argparse
import hashlib
import shutil
import zipfile

HERE=Path(__file__).resolve().parent
NAME="paper1_dual_residual_common_g_20261212"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def main(destination):
    destination=destination.resolve()
    folder=destination/NAME
    folder.mkdir(parents=True,exist_ok=True)
    names=[path.relative_to(HERE) for path in HERE.rglob("*")
           if path.is_file() and "__pycache__" not in path.parts
           and path.name!="SHA256SUMS.txt"]
    entries={name.as_posix():sha(HERE/name) for name in sorted(names)}
    manifest=HERE/"SHA256SUMS.txt"
    manifest.write_text("".join(f"{digest}  {name}\n" for name,digest in entries.items()),
                        encoding="utf8",newline="\n")
    entries[manifest.name]=sha(manifest)
    for name,digest in entries.items():
        source=HERE/name
        target=folder/name
        if source.resolve()!=target.resolve():
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(source,target)
        assert sha(target)==digest,name
    archive=destination/(NAME+".zip")
    with zipfile.ZipFile(archive,"w",allowZip64=True) as output:
        for name in sorted(entries):
            info=zipfile.ZipInfo(NAME+"/"+name,date_time=(2026,12,12,0,0,0))
            fmt=zipfile.ZIP_STORED if name.endswith((".gz",".npz",".png",".pdf")) else zipfile.ZIP_DEFLATED
            output.writestr(info,(folder/name).read_bytes(),compress_type=fmt,compresslevel=6)
    with zipfile.ZipFile(archive) as packaged:
        assert packaged.testzip() is None
        assert set(packaged.namelist())=={NAME+"/"+name for name in entries}
        for name,digest in entries.items():
            with packaged.open(NAME+"/"+name) as member:
                assert hashlib.file_digest(member,"sha256").hexdigest()==digest,name
    digest=sha(archive)
    archive.with_suffix(".zip.sha256").write_text(f"{digest}  {archive.name}\n",encoding="ascii",newline="\n")
    print(f"{len(entries)} verified files, {archive.stat().st_size} bytes, SHA-256 {digest}")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("destination",type=Path)
    main(parser.parse_args().destination)
