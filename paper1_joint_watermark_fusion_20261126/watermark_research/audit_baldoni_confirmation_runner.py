"""Read-only old-W5 regression gate for the new confirmation runner."""
import json
import hashlib
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
COMPARATOR = Path(r"C:\Users\zhongxin\shixidoc\paperlast-watermark-w1\paper1_watermark_early_detection_20261125\comparators")
sys.path.insert(0, str(COMPARATOR))
import experiment as exp
import rotation_markov as markov
import run_baldoni_w5_confirmation as confirm

HERE = Path(__file__).resolve().parent


def main():
    run = json.loads((COMPARATOR / "markov_confirm" / "RUN.json").read_text(encoding="utf-8"))
    model = exp.old.backend("unstable")[1]
    max_error = {"early_link": 0., "attack_mse": 0., "recovery_mse": 0.}
    for scene in range(6):
        source, _, physical, ops, uniforms, negative = markov.streams(32, 16, 0, scene, 0, 2)
        threshold = float(run["thresholds"]["unstable"][
            "quarter_no_repeat_exact"]["threshold"])
        result = confirm.run_arm(0, model, physical, ops, uniforms, negative,
                                 scene, 2, 0, "A_no_repeat", threshold)
        with np.load(COMPARATOR / "markov_confirm" / f"unstable_attack_{scene}.npz") as archive:
            start, stop = 0, 32
            for endpoint, key in (("early_link", "quarter_no_repeat_exact_early_link"),
                                  ("attack_mse", "quarter_no_repeat_exact_attack_mse"),
                                  ("recovery_mse", "quarter_no_repeat_exact_recovery_mse")):
                left = np.asarray(result[endpoint])
                right = archive[key][start:stop]
                max_error[endpoint] = max(max_error[endpoint],
                                          float(np.max(np.abs(left - right))))
                if endpoint == "early_link":
                    np.testing.assert_array_equal(left, right)
                elif max_error[endpoint] > 3e-10:
                    raise AssertionError((scene, endpoint, max_error[endpoint]))
    if max_error["early_link"] != 0.:
        raise AssertionError(max_error)
    receipt = {"status": "PASS_confirmation_A_old_W5_regression",
               "stage": "old namespace 16 only; no confirmation paths generated",
               "W5_RUN_sha256": confirm.sha(COMPARATOR / "markov_confirm" / "RUN.json"),
               "audit_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               "runner_sha256": hashlib.sha256(Path(confirm.__file__).read_bytes()).hexdigest(),
               "A_max_endpoint_errors": max_error,
               "scene_count": 6, "paths_per_scene": 32}
    (HERE / "BALDONI_CONFIRM_A_REGRESSION.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
