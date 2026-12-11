"""Experimental constants, pinned inputs and CSV output."""
from pathlib import Path
import csv
import json

HERE = Path(__file__).resolve().parent
P = json.loads((HERE/"protocol.json").read_bytes())


def write_csv(path, rows):
    with Path(path).open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
