"""Enumerate the full 2-D signed-permutation universe without source filtering."""
import csv
import hashlib
import itertools
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent


def main():
    rows = []
    for perm in ((0, 1), (1, 0)):
        for signs in itertools.product((-1, 1), repeat=2):
            matrix = [[0, 0], [0, 0]]
            for row, col in enumerate(perm):
                matrix[row][col] = signs[row]
            rows.append({"index": len(rows), "permutation": list(perm),
                         "row_signs": list(signs), "matrix_json": json.dumps(matrix),
                         "source_feasibility": "NOT_EVALUATED_without original Baldoni predicate"})
    path = OUT / "BALDONI_SIGNED_PERMUTATION_UNIVERSE.csv"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    report = {"status": "PASS_enumerated_2d_signed_permutation_universe",
              "matrices": len(rows), "criterion_applied": False,
              "output_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    (OUT / "BALDONI_SIGNED_PERMUTATION_UNIVERSE.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
