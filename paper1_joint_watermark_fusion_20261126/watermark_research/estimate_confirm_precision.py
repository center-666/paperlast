"""Estimate paired early-detection precision from the opened W5 A/B paths."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

W5 = Path(r"C:\Users\zhongxin\shixidoc\paperlast-watermark-w1\paper1_watermark_early_detection_20261125\comparators\markov_confirm")
OUT = Path(__file__).resolve().parent
W5_RUN = W5 / "RUN.json"
Z95 = 1.959963984540054


def main():
    strata = []
    detail = []
    for model in ("unstable", "stable"):
        for scene in range(6):
            with np.load(W5 / f"{model}_attack_{scene}.npz") as archive:
                a = archive["quarter_no_repeat_exact_early_link"].mean(axis=1)
                b = archive["quarter_iid_exact_early_link"].mean(axis=1)
                difference = a - b
                strata.append((model, scene, difference))
                a_success = archive["quarter_no_repeat_exact_early_link"].astype(bool)
                b_success = archive["quarter_iid_exact_early_link"].astype(bool)
                detail.append({"model": model, "scene": scene, "n": len(a),
                               "difference_mean": float(difference.mean()),
                               "difference_variance": float(difference.var(ddof=1)),
                               "path_disagreement_fraction": float(np.mean(difference != 0)),
                               "edge_A_only": int(np.sum(a_success & ~b_success)),
                               "edge_B_only": int(np.sum(b_success & ~a_success)),
                               "edge_both": int(np.sum(a_success & b_success)),
                               "edge_neither": int(np.sum(~a_success & ~b_success))})
    sums = []
    for label, chosen in (("all12", strata),
                          ("unstable6", [x for x in strata if x[0] == "unstable"])):
        s = len(chosen)
        sum_var = sum(float(x[2].var(ddof=1)) for x in chosen)
        estimates = []
        for half_width in (.01, .005, .0025):
            per_stratum = int(np.ceil(Z95**2 * sum_var / (s**2 * half_width**2)))
            estimates.append({"target_two_sided_95_half_width": half_width,
                              "balanced_paths_per_stratum": per_stratum,
                              "total_paths": per_stratum * s})
        sums.append({"scope": label, "strata": s, "sum_path_variances": sum_var,
                     "opened_paths_per_stratum": 512,
                     "opened_difference_sd_pooled": float(np.sqrt(sum_var/s)),
                     "precision_scenarios": estimates})
    path = OUT / "W5_CONFIRM_PRECISION.csv"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(detail[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(detail)
    result = {"status": "PASS_W5_development_precision_estimate",
              "stage": "post-hoc design calculation on already-open W5 paths; not a sample-size lock",
              "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "W5_RUN_sha256": hashlib.sha256(W5_RUN.read_bytes()).hexdigest(),
              "endpoint": "path-average across the six attacked edges of first-three-report at-least-once detection difference A minus B",
              "unit": "Physical path, with paths paired within scene and scenes equally weighted",
              "method": "Normal approximation to stratified paired mean; assumes balanced n and independent paths. Does not include an additional random-effect penalty for independent key-schedule batches.",
              "limitations": ["A-B variances are only proxies for A-C/A-D.",
                              "C/D key-batch variance is unmeasured.",
                              "Rare-event precision requires a separate binomial/paired-event design."],
              "sample_size_scenarios": sums,
              "output_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    (OUT / "W5_CONFIRM_PRECISION.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
