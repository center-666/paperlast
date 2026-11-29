"""Post-hoc W5 development replay for Baldoni-local C and four-state D schedules."""
import csv
import hashlib
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.stats import beta

COMPARATOR = Path(r"C:\Users\zhongxin\shixidoc\paperlast-watermark-w1\paper1_watermark_early_detection_20261125\comparators")
sys.path.insert(0, str(COMPARATOR))
import experiment as exp
import rotation_markov as markov

OUT = Path(__file__).resolve().parent
W5 = COMPARATOR / "markov_confirm"
PENDUBOT = OUT / "BALDONI_PENDUBOT_VERIFICATION.json"
MATRIX_JSON = OUT / "W5_BALDONI_CODEBOOK_SUMMARY.json"
SEED_BASE = [20261129, 9374424, 29]
CAL_N = 4096
HOLDOUT_N = 4096
ATTACK_N = 512
CHUNK = 32
BOOT = 20000
ARMS = ("A_no_repeat", "C_baldoni_local", "D_four_state")
METHOD_MATRIX = {
    "A_no_repeat": "quarter_no_repeat_exact",
    "C_baldoni_local": "baldoni_local_exact",
    "D_four_state": "four_state_fibonacci_exact",
}
PUBLISHED_P = [418, 721, 1, 303, 147, 93, 187, 346, 397, 539,
               420, 686, 205, 879, 28, 671, 418, 559, 141, 199]
P_RANGE = (1, 1000)
N_RANGE = (0, 999)  # Source does not state the support of n. This is a locked local adapter.
MATRICES_C = np.asarray([
    [[0, 1], [1, 0]], [[0, -1], [-1, 0]], [[0, 1], [-1, 0]],
    [[0, -1], [1, 0]], [[1, 0], [0, -1]], [[-1, 0], [0, 1]],
], dtype=float)
MATRICES_D = markov.ROT.astype(float)
SCHEDULE_DIAGNOSTICS = []


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@lru_cache(maxsize=None)
def ramp_table(p, m, maximum_n):
    values = [(p + 4 + n * (n + 5) // 2) % m for n in range(min(p + 1, maximum_n + 1))]
    while len(values) <= maximum_n:
        n = len(values)
        values.append((values[n - 1] + values[n - p - 1]) % m)
    return np.asarray(values, dtype=np.uint8)


def key_schedule(n_paths, model_index, scene, population, batch, sender_indices, m):
    root = np.random.SeedSequence([*SEED_BASE, model_index, scene, population, batch])
    rng = np.random.default_rng(root)
    n_senders = len(sender_indices)
    p_draws = rng.integers(P_RANGE[0], P_RANGE[1] + 1,
                           size=(n_paths, 30, n_senders), dtype=np.int32)
    n_draws = rng.integers(N_RANGE[0], N_RANGE[1] + 1,
                           size=(n_paths, 150, n_senders), dtype=np.int32)
    codes = np.empty((n_paths, 150, n_senders), dtype=np.uint8)
    for block in range(30):
        tick_start = block * 5
        tick_stop = min(tick_start + 5, 150)
        for local_path in range(n_paths):
            for local_sender in range(n_senders):
                p = int(p_draws[local_path, block, local_sender])
                ns = n_draws[local_path, tick_start:tick_stop, local_sender]
                table = ramp_table(p, m, N_RANGE[1])
                codes[local_path, tick_start:tick_stop, local_sender] = table[ns]
    matrices = MATRICES_C if m == 6 else MATRICES_D
    return matrices[codes], {"p": p_draws, "n": n_draws, "code": codes}


def attack_delta(keys, fixture, onset, stop):
    n = len(keys)
    delta = np.zeros((n, 150, 6, 2), dtype=float)
    template = fixture[None, ...]
    delta[:, onset:stop] = (keys[:, onset:stop] @ template[..., None])[..., 0]
    return delta


def late_large_count(gate, delta, onset, stop):
    result = np.zeros(len(gate), dtype=np.int16)
    for path in range(len(gate)):
        for edge in range(6):
            alarms = np.flatnonzero(gate[path, onset:stop, edge])
            if not alarms.size:
                continue
            first = onset + int(alarms[0])
            later = np.arange(first + 1, stop)
            accepted = later[~gate[path, later, edge]]
            result[path] += int(np.count_nonzero(
                np.linalg.norm(delta[path, accepted, edge], axis=1) >= 100.))
    return result


def run_arm(model_index, model, physical, ops, uniforms, scene, population,
            batch, arm, threshold=None):
    source, _, _, common_g, _ = exp.old.backend(exp.MODEL[model_index])
    raw = physical.y[:, :, model.links[:, 1]]
    onset = markov.ONSETS[scene % 2] if population == 2 else 0
    stop = onset + 60 if population == 2 else 150
    if arm == "A_no_repeat":
        all_key, all_codes = markov.quarter_keys(uniforms, True)
        key = all_key[:, :, model.links[:, 1]]
        codes = all_codes[:, :, model.links[:, 1]]
    elif arm == "C_baldoni_local":
        key, schedule = key_schedule(len(raw), model_index, scene, population, batch,
                                     model.links[:, 1], 6)
        codes = schedule["code"]
    else:
        key, schedule = key_schedule(len(raw), model_index, scene, population, batch,
                                     model.links[:, 1], 4)
        codes = schedule["code"]
    if population == 2:
        code_count = 6 if arm == "C_baldoni_local" else 4
        for sender_column, sender in enumerate(model.links[:, 1]):
            sender_codes = codes[:, :, sender_column]
            counts = np.bincount(sender_codes.ravel(), minlength=code_count)
            transition = np.bincount(
                (sender_codes[:, :-1].ravel() * code_count + sender_codes[:, 1:].ravel()),
                minlength=code_count * code_count).reshape(code_count, code_count)
            longest = 1
            for path_codes in sender_codes:
                run_length = 1
                for tick in range(1, len(path_codes)):
                    run_length = run_length + 1 if path_codes[tick] == path_codes[tick - 1] else 1
                    longest = max(longest, run_length)
            SCHEDULE_DIAGNOSTICS.append({
                "dynamics": exp.MODEL[model_index], "scene": scene, "arm": arm,
                "batch": batch, "sender": int(sender), "codebook_size": code_count,
                "code_frequency_counts": json.dumps(counts.tolist()),
                "transition_count_matrix": json.dumps(transition.tolist()),
                "longest_repeat_segment_in_batch": longest,
            })
    delta = np.zeros_like(raw)
    if population == 2:
        fixture = source.rotated_raw_attack(model, markov.ANGLES[scene // 2])[0][50:110]
        delta = attack_delta(key, fixture, onset, stop)
    score = exp.receiver.matched(raw + delta, key, ops)
    if threshold is None:
        return score[:, 5:].max(axis=(1, 2)), None
    gate = score > threshold
    if population == 1:
        fwer = gate[:, 5:].any(axis=(1, 2))
        world = common_g(model, physical, delta, sender_packets=physical.y,
                         gate_override=gate)
        error = np.sum((world.post - physical.x[:, :, None]) ** 2, axis=-1)
        health_mse = error[:, 20:, model.receiver_ids].mean(axis=(1, 2))
        return fwer.astype(np.uint8), health_mse
    if population == 2:
        early = gate[:, onset:onset + 3].any(axis=1).astype(np.uint8)
        world = common_g(model, physical, delta, sender_packets=physical.y,
                         gate_override=gate)
        error = np.sum((world.post - physical.x[:, :, None]) ** 2, axis=-1)
        attack_mse = error[:, onset:stop, model.receiver_ids].mean(axis=(1, 2))
        recovery_mse = error[:, stop:, model.receiver_ids].mean(axis=(1, 2))
        late = late_large_count(gate, delta, onset, stop)
        return {"early_link": early, "attack_mse": attack_mse,
                "recovery_mse": recovery_mse, "late_large_count": late,
                "prior_alarm": gate[:, :onset].any(axis=(1, 2)).astype(np.uint8)}
    return None


def chunks(n):
    return [(batch, min(CHUNK, n - batch * CHUNK))
            for batch in range((n + CHUNK - 1) // CHUNK)]


def calibrate_and_holdout(model_index):
    model_name = exp.MODEL[model_index]
    model = exp.old.backend(model_name)[1]
    tags = ["A_no_repeat", "C_baldoni_local", "D_four_state"] if model_index == 0 else ["A_no_repeat", "D_four_state"]
    maxima = {arm: [] for arm in tags}
    for batch, size in chunks(CAL_N):
        _, _, physical, ops, uniforms, _ = markov.streams(size, 16, model_index, 0, batch, 0)
        for arm in tags:
            values, _ = run_arm(model_index, model, physical, ops, uniforms,
                                0, 0, batch, arm)
            maxima[arm].extend(values.tolist())
    thresholds = {}
    rank = int(np.ceil((CAL_N + 1) * .95))
    for arm in tags:
        thresholds[arm] = float(np.sort(maxima[arm])[rank - 1])
    original_run = json.loads((W5 / "RUN.json").read_text(encoding="utf-8"))
    original_A = {model: float(original_run["thresholds"][model]["quarter_no_repeat_exact"]["threshold"])
                  for model in exp.MODEL}
    if thresholds["A_no_repeat"] != original_A[model_name]:
        raise AssertionError("A calibration threshold does not reproduce frozen W5")
    counts = {arm: 0 for arm in tags}
    health_losses = {arm: [] for arm in tags}
    for batch, size in chunks(HOLDOUT_N):
        _, _, physical, ops, uniforms, _ = markov.streams(size, 16, model_index, 0, batch, 1)
        for arm in tags:
            fwer, mse = run_arm(model_index, model, physical, ops, uniforms,
                                0, 1, batch, arm, thresholds[arm])
            counts[arm] += int(fwer.sum())
            health_losses[arm].extend(mse.tolist())
    print("health calibration/holdout complete", model_name, flush=True)
    return tags, thresholds, {arm: {"events": counts[arm], "n": HOLDOUT_N,
                                    "fwer": counts[arm] / HOLDOUT_N,
                                    "ci95": clopper_pearson(counts[arm], HOLDOUT_N),
                                    "health_mse": float(np.mean(health_losses[arm]))}
                             for arm in tags}


def clopper_pearson(k, n, alpha=.05):
    lower = 0. if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    upper = 1. if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return [lower, upper]


def bootstrap_contrast(strata, left, right):
    rng = np.random.default_rng(np.random.SeedSequence([*SEED_BASE, 777, len(strata)]))
    points = {}
    draws = {}
    endpoints = ("early_path", "attack_mse", "recovery_mse", "late_path")
    for endpoint in endpoints:
        values = []
        boot = np.zeros(BOOT)
        for scene in strata:
            a = scene[left][endpoint]
            b = scene[right][endpoint]
            d = a - b
            values.append(float(d.mean()))
            pieces = []
            for start in range(0, BOOT, 500):
                n = min(500, BOOT - start)
                index = rng.integers(0, len(d), size=(n, len(d)))
                pieces.append(d[index].mean(axis=1) / len(strata))
            boot += np.concatenate(pieces)
        points[endpoint] = float(np.mean(values))
        draws[endpoint] = [points[endpoint], float(np.quantile(boot, .025)),
                           float(np.quantile(boot, .975))]
    return draws


def main():
    pendubot = json.loads(PENDUBOT.read_text(encoding="utf-8"))
    codebook_summary = json.loads(MATRIX_JSON.read_text(encoding="utf-8"))
    thresholds, health = {}, {}
    for model_index in range(2):
        tags, threshold, report = calibrate_and_holdout(model_index)
        thresholds[exp.MODEL[model_index]] = threshold
        health[exp.MODEL[model_index]] = report
    paths = []
    scene_cache = []
    for model_index, model_name in enumerate(exp.MODEL):
        model = exp.old.backend(model_name)[1]
        arms = ["A_no_repeat", "D_four_state"] + (["C_baldoni_local"] if model_index == 0 else [])
        for scene in range(6):
            cell = {arm: {"early_link": [], "attack_mse": [], "recovery_mse": [],
                          "late_large_count": [], "prior_alarm": []} for arm in arms}
            source = exp.old.backend(model_name)[0]
            for batch, size in chunks(ATTACK_N):
                _, _, physical, ops, uniforms, _ = markov.streams(
                    size, 16, model_index, scene, batch, 2)
                for arm in arms:
                    result = run_arm(model_index, model, physical, ops, uniforms,
                                     scene, 2, batch, arm, thresholds[model_name][arm])
                    for endpoint, values in result.items():
                        cell[arm][endpoint].extend(values.tolist())
            cell_arrays = {}
            for arm in arms:
                data = {k: np.asarray(v) for k, v in cell[arm].items()}
                cell_arrays[arm] = {
                    "early_path": data["early_link"].mean(axis=1),
                    "early_link": data["early_link"].astype(bool),
                    "attack_mse": data["attack_mse"],
                    "recovery_mse": data["recovery_mse"],
                    "late_path": (data["late_large_count"] > 0).astype(float),
                    "late_count": data["late_large_count"],
                    "prior_alarm": data["prior_alarm"],
                }
                for path_id in range(ATTACK_N):
                    paths.append({"dynamics": model_name, "scene": scene,
                                  "model_index": model_index, "path_id": path_id,
                                  "arm": arm,
                                  "early_link_rate": float(cell_arrays[arm]["early_path"][path_id]),
                                  "early_link_mask_json": json.dumps(
                                      np.asarray(data["early_link"][path_id], dtype=int).tolist()),
                                  "attack_mse": float(data["attack_mse"][path_id]),
                                  "recovery_mse": float(data["recovery_mse"][path_id]),
                                  "late_large_count": int(data["late_large_count"][path_id]),
                                  "prior_alarm": int(data["prior_alarm"][path_id]),
                                  "key_schedule_namespace": json.dumps(SEED_BASE + [model_index, scene, 2, path_id // CHUNK]),
                                  "codebook_modulus": 6 if arm == "C_baldoni_local" else 4})
            # Retain A, C, D per scene with same CRN physics and independent method key streams.
            scene_cache.append({"dynamics": model_name, "scene": scene, **cell_arrays})
            # A is also anchored to the existing W5 stored endpoints on identical physical path IDs.
            with np.load(W5 / f"{model_name}_attack_{scene}.npz") as archive:
                stored_early = archive["quarter_no_repeat_exact_early_link"].mean(axis=1)
                stored_mse = archive["quarter_no_repeat_exact_attack_mse"]
                stored_recovery = archive["quarter_no_repeat_exact_recovery_mse"]
                if np.max(np.abs(cell_arrays["A_no_repeat"]["early_path"] - stored_early)) > 2e-12:
                    raise AssertionError((model_name, scene, "A early replay differs"))
                if np.max(np.abs(cell_arrays["A_no_repeat"]["attack_mse"] - stored_mse)) > 3e-10:
                    raise AssertionError((model_name, scene, "A MSE replay differs"))
                if np.max(np.abs(cell_arrays["A_no_repeat"]["recovery_mse"] - stored_recovery)) > 3e-10:
                    raise AssertionError((model_name, scene, "A recovery replay differs"))
            print("attack scene complete", model_name, scene, flush=True)
    comparisons = {}
    for model_name in exp.MODEL:
        subset = [x for x in scene_cache if x["dynamics"] == model_name]
        comparisons[f"{model_name}_A_minus_D"] = bootstrap_contrast(subset, "A_no_repeat", "D_four_state")
        if model_name == "unstable":
            comparisons["unstable_A_minus_C"] = bootstrap_contrast(subset, "A_no_repeat", "C_baldoni_local")
            comparisons["unstable_C_minus_D"] = bootstrap_contrast(subset, "C_baldoni_local", "D_four_state")
    path_file = OUT / "BALDONI_W5_DEV_PATHS.csv"
    with path_file.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(paths[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(paths)
    health_rows = []
    for model_name in exp.MODEL:
        for arm, values in health[model_name].items():
            health_rows.append({"dynamics": model_name, "arm": arm, **values})
    with (OUT / "BALDONI_W5_DEV_HEALTH.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(health_rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(health_rows)
    schedule_file = OUT / "BALDONI_W5_DEV_SCHEDULE_DIAGNOSTICS.csv"
    with schedule_file.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(SCHEDULE_DIAGNOSTICS[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(SCHEDULE_DIAGNOSTICS)
    receipt = {"status": "PASS_old_W5_path_development_comparison",
               "stage": "post-hoc W5 split-16 replay; no independent confirmation",
               "paper_pdf_sha256": pendubot["paper_pdf_sha256"],
               "Pendubot_verified_codebook": pendubot["feasible_matrices_paper_order"],
               "W5_codebook_summary_sha256": sha(MATRIX_JSON),
               "W5_RUN_sha256": sha(W5 / "RUN.json"),
               "runner_sha256": sha(Path(__file__)),
               "methods": {"A_no_repeat": "Frozen four-state no-repeat quarter-turn schedule.",
                           "C_baldoni_local": "Six Pendubot-verified feasible signed permutations, same listed order, local H_j interface. Unstable cases only.",
                           "D_four_state": "Same four rotations as A, indexed by the source-derived p-ramp scheduler modulo 4."},
               "scheduler": {"p_range": P_RANGE, "p_refresh_every_ticks": 5,
                            "n_range_local_adapter": N_RANGE,
                            "n_range_not_given_by_source": True,
                            "p_refresh_alignment": "W5 tick 0, then every five ticks",
                            "independent_schedule": "Each path and sender gets an independent p/n schedule. C and D share the same p/n sequence within a path, then reduce the same Fibonacci p-ramp value modulo 6 or 4 respectively. Paths do not share a fixed schedule.",
                            "seed_root": SEED_BASE},
               "thresholds": thresholds, "health_holdout": health,
               "attack_scenarios": 12, "paths_per_scenario": ATTACK_N,
               "path_summary_sha256": sha(path_file),
               "health_summary_sha256": sha(OUT / "BALDONI_W5_DEV_HEALTH.csv"),
               "schedule_diagnostics_sha256": sha(schedule_file),
               "schedule_diagnostics_rows": len(SCHEDULE_DIAGNOSTICS),
               "paired_scene_equal_weight_bootstrap": BOOT,
               "comparisons_no_repeat_minus_comparator": comparisons,
               "A_regression": "Reconstructed A early-link masks and attack MSE match opened W5 pathwise endpoints to 2e-12 and 3e-10.",
               "interpretation_limits": ["Only old W5 development paths were reused.",
                                         "No C/D independent confirmation was run.",
                                         "The source did not specify n support, so [0,999] is a local adapter and must be frozen/declared as such.",
                                         "Stable model has no unstable eigenmode and is outside the source feasibility premise; D is an engineering control there."]}
    (OUT / "BALDONI_W5_DEV_RECEIPT.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": receipt["status"], "health": health,
                      "comparisons": comparisons}, indent=2))


if __name__ == "__main__":
    main()
