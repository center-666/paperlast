"""Record W5 sender/model facts needed before applying a source coding criterion."""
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
W5_RUN = COMPARATOR / "markov_confirm" / "RUN.json"


def main():
    rows = []
    for model_name in exp.MODEL:
        model = exp.old.backend(model_name)[1]
        eigenvalues, eigenvectors = np.linalg.eig(model.A)
        unstable = [(eigenvectors[:,i].real / np.linalg.norm(eigenvectors[:,i].real))
                    for i, value in enumerate(eigenvalues) if abs(value) > 1 + 1e-10]
        for edge, (receiver, sender) in enumerate(model.links):
            h = model.H[int(sender)]
            support = sorted(set(int(k) for vector in unstable
                                 for k in np.flatnonzero(np.abs(h @ vector) > 1e-12)))
            rows.append({"dynamics": model_name, "edge": edge,
                         "receiver": int(receiver), "sender": int(sender),
                         "state_dimension": int(model.A.shape[0]),
                         "packet_dimension": int(h.shape[0]),
                         "H_rank": int(np.linalg.matrix_rank(h)),
                         "H_condition": float(np.linalg.cond(h)),
                         "A_eigenvalues": json.dumps([[float(v.real), float(v.imag)] for v in eigenvalues]),
                         "unstable_eigenvalue_count": len(unstable),
                         "projected_unstable_coordinate_support_zero_based": json.dumps(support),
                         "source_feasibility_condition": "NOT_EVALUATED_without Baldoni full-text feasibility predicate",
                         "signed_permutation_codebook_size": "PENDING_source_predicate"})
    path = OUT / "W5_SENDER_APPLICABILITY.csv"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    report = {"status": "PASS_W5_sender_dimensions_and_dynamics_audited",
              "scope": "Raw W5 interface facts only. No Baldoni codebook feasibility claim is made until the source criterion is verified.",
              "audit_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "W5_RUN_sha256": hashlib.sha256(W5_RUN.read_bytes()).hexdigest(),
              "sender_rows": len(rows),
              "output_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
              "model_summary": [{"dynamics": name,
                                 "A_eigenvalues": rows[6*i]["A_eigenvalues"],
                                 "unstable_eigenvalue_count": rows[6*i]["unstable_eigenvalue_count"],
                                 "all_sender_H_full_row_rank": all(int(r["H_rank"]) == int(r["packet_dimension"])
                                                                   for r in rows[6*i:6*i+6])}
                                for i, name in enumerate(exp.MODEL)]}
    (OUT / "W5_SENDER_APPLICABILITY.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
