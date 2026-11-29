"""Apply the verified Baldoni signed-permutation feasibility test to W5 senders."""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

COMPARATOR = Path(r"C:\Users\zhongxin\shixidoc\paperlast-watermark-w1\paper1_watermark_early_detection_20261125\comparators")
sys.path.insert(0, str(COMPARATOR))
import experiment as exp

OUT = Path(__file__).resolve().parent
CODEBOOK = [np.array(x, dtype=int) for x in (
    [[0, 1], [1, 0]], [[0, -1], [-1, 0]], [[0, 1], [-1, 0]],
    [[0, -1], [1, 0]], [[1, 0], [0, -1]], [[-1, 0], [0, 1]])]


def main():
    rows = []
    for model_name in exp.MODEL:
        model = exp.old.backend(model_name)[1]
        eigenvalues, eigenvectors = np.linalg.eig(model.A)
        unstable = [(eigenvalues[i], eigenvectors[:, i].real /
                     np.linalg.norm(eigenvectors[:, i].real))
                    for i in range(len(eigenvalues)) if abs(eigenvalues[i]) > 1 + 1e-10]
        for edge, (receiver, sender) in enumerate(model.links):
            H = model.H[int(sender)]
            projections = [H @ vector for _, vector in unstable]
            for code_index, matrix in enumerate(CODEBOOK):
                ratios = []
                feasible = bool(unstable)
                for projection in projections:
                    ratio = abs(float(projection.T @ matrix @ projection)) / (
                        np.linalg.norm(matrix @ projection) * np.linalg.norm(projection))
                    ratios.append(ratio)
                    feasible &= abs(ratio - 1.) > 1e-10
                rows.append({"dynamics": model_name, "edge": edge,
                             "receiver": int(receiver), "sender": int(sender),
                             "codebook_index": code_index,
                             "matrix": json.dumps(matrix.tolist()),
                             "H_rank": int(np.linalg.matrix_rank(H)),
                             "unstable_eigenvalues": json.dumps(
                                 [[float(v.real), float(v.imag)] for v, _ in unstable]),
                             "normalized_absolute_inner_products": json.dumps(ratios),
                             "source_predicate_feasible": int(feasible),
                             "theorem_premise": "unstable modes exist" if unstable else
                                                "not applicable: no unstable eigenmode"})
    path = OUT / "W5_BALDONI_CODEBOOK_BY_SENDER.csv"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    summary = []
    for model_name in exp.MODEL:
        subset = [r for r in rows if r["dynamics"] == model_name]
        for edge in range(6):
            edge_rows = [r for r in subset if r["edge"] == edge]
            feasible_indices = sorted({int(r["codebook_index"]) for r in edge_rows
                                       if r["source_predicate_feasible"]})
            summary.append({"dynamics": model_name, "edge": edge,
                            "sender": edge_rows[0]["sender"],
                            "source_premise": edge_rows[0]["theorem_premise"],
                            "feasible_codebook_indices": feasible_indices,
                            "feasible_codebook_size": len(feasible_indices),
                            "feasible_matrices": [json.loads(edge_rows[i]["matrix"])
                                                   for i in feasible_indices]})
    (OUT / "W5_BALDONI_CODEBOOK_SUMMARY.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    report = {"status": "PASS_verified_source_predicate_applied_to_W5_interfaces",
              "Pendubot_source_predicate_verified_in": "BALDONI_PENDUBOT_VERIFICATION.json",
              "rows": len(rows),
              "output_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
              "summary_sha256": hashlib.sha256(
                  (OUT / "W5_BALDONI_CODEBOOK_SUMMARY.json").read_bytes()).hexdigest(),
              "scope": "Algebraic criterion evaluated on W5 A,H and unstable eigenmodes. Stable cases have no unstable mode, so the source design premise is inapplicable even though matrices are numerically computable."}
    (OUT / "W5_BALDONI_CODEBOOK_RECEIPT.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"receipt": report, "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
