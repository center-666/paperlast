"""Design-only sample-size calculations from the opened paired W5 development paths."""
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
Z95 = 1.959963984540054
CHUNK = 32


def main():
    paths = list(csv.DictReader((OUT / "BALDONI_W5_DEV_PATHS.csv").open(encoding="utf-8")))
    results = []
    for comparator, scope, dynamics_name in (("C_baldoni_local", "primary_A_minus_C", "unstable"),
                                             ("D_four_state", "secondary_A_minus_D_unstable", "unstable"),
                                             ("D_four_state", "secondary_A_minus_D_stable", "stable")):
        scene_rows = []
        for scene in range(6):
            by_arm = {}
            for arm in ("A_no_repeat", comparator):
                by_arm[arm] = {int(r["path_id"]): float(r["early_link_rate"])
                               for r in paths if r["dynamics"] == dynamics_name and
                               int(r["scene"]) == scene and r["arm"] == arm}
            difference = np.asarray([by_arm["A_no_repeat"][i] - by_arm[comparator][i]
                                     for i in range(512)])
            batch_means = np.asarray([difference[i:i + CHUNK].mean()
                                      for i in range(0, 512, CHUNK)])
            scene_rows.append({"scene": scene, "path_variance": float(difference.var(ddof=1)),
                               "batch_mean_variance": float(batch_means.var(ddof=1)),
                               "mean_difference": float(difference.mean()),
                               "discordant_path_fraction": float(np.mean(difference != 0))})
        for unit in ("path_independent", "schedule_batch_cluster"):
            variance_values = [r["path_variance"] if unit == "path_independent" else r["batch_mean_variance"]
                               for r in scene_rows]
            strata = len(scene_rows)
            sum_variances = sum(variance_values)
            rows_per_unit = 1 if unit == "path_independent" else CHUNK
            sample_scenarios = []
            for half_width in (.01, .005, .0025):
                units_per_scene = max(1, math.ceil(Z95**2 * sum_variances /
                                                  (strata**2 * half_width**2)))
                sample_scenarios.append({"target_95_half_width": half_width,
                                         "units_per_scene": units_per_scene,
                                         "paths_per_scene": units_per_scene * rows_per_unit,
                                         "total_paths": units_per_scene * rows_per_unit * strata})
            results.append({"scope": scope, "key_schedule_unit": unit,
                            "scene_count": strata, "sum_stratum_variances": sum_variances,
                            "development_n_paths_per_scene": 512,
                            "sample_scenarios": sample_scenarios,
                            "stratum_detail": scene_rows})
    out = OUT / "BALDONI_CONFIRM_PRECISION.json"
    receipt = {"status": "PASS_design_only_precision_calculation",
               "development_path_file_sha256": hashlib.sha256(
                   (OUT / "BALDONI_W5_DEV_PATHS.csv").read_bytes()).hexdigest(),
               "method": "Normal approximation to equal-scene-weighted path-paired mean. Batch-cluster variant resamples 32-path PRNG key-schedule chunks as the outer unit.",
               "warning": "Developed on already-viewed W5 physical paths and one fixed schedule namespace. This is not a sample-size lock; it does not estimate physical-path distribution shift or future key-seed batch variance.",
               "results": results}
    out.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
