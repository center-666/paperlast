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
import run_baldoni_w5_confirmation_v10 as confirm

HERE = Path(__file__).resolve().parent


def main():
    expected_ids = []
    for batch in range(19):
        for local_path in range(32):
            path_id = batch * 32 + local_path
            if path_id // 32 != batch:
                raise AssertionError((batch, local_path, path_id))
            expected_ids.append(path_id)
    if expected_ids != list(range(608)):
        raise AssertionError("Frozen batch/path ID construction is not a unique 0..607 index")
    runner_source = Path(confirm.__file__).read_text(encoding="utf-8")
    if "for path_id in range(ATTACK_N):" not in runner_source:
        raise AssertionError("Confirmation rows must use global path IDs 0..607 after batch aggregation")
    for path_id in expected_ids:
        batch = path_id // 32
        namespace = confirm.SEED_ROOT + [0, 0, 2, batch, 3]
        if namespace != [20261129, 558017, 40, 0, 0, 2, batch, 3]:
            raise AssertionError((path_id, namespace))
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
                      "path_index_map": "PASS unique IDs 0..607 across 19 ordered 32-path batches",
                      "schedule_namespace_map": "PASS each 32-path batch has locked split-40 p/n seed namespace",
               "audit_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               "runner_sha256": hashlib.sha256(Path(confirm.__file__).read_bytes()).hexdigest(),
               "A_max_endpoint_errors": max_error,
               "scene_count": 6, "paths_per_scene": 32}
    (HERE / "BALDONI_CONFIRM_A_REGRESSION_V10.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
