"""Frozen, new-namespace confirmation runner for A/C/D on W5-compatible cells."""
import csv
import hashlib
import json
import sys
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.stats import beta

COMPARATOR = Path(r"C:\Users\zhongxin\shixidoc\paperlast-watermark-w1\paper1_watermark_early_detection_20261125\comparators")
sys.path.insert(0, str(COMPARATOR))
import experiment as exp
import rotation_markov as markov

OUT = Path(__file__).resolve().parent / "confirm_20261129_v10"
W5 = COMPARATOR / "markov_confirm"
PENDUBOT = Path(__file__).resolve().parent / "BALDONI_PENDUBOT_VERIFICATION.json"
CODEBOOK_RECEIPT = Path(__file__).resolve().parent / "W5_BALDONI_CODEBOOK_RECEIPT.json"
CONFIRM_SPLIT = 40
SEED_ROOT = [20261129, 558017, 40]
CAL_N = 4096
HOLDOUT_N = 4096
ATTACK_N = 608
CHUNK = 32
BOOT = 20000
ARMS = ("A_no_repeat", "C_baldoni_local", "D_four_state")
HEALTH_ARMS = ARMS + ("negative_reference",)
PUBLISHED_P = [418, 721, 1, 303, 147, 93, 187, 346, 397, 539,
               420, 686, 205, 879, 28, 671, 418, 559, 141, 199]
P_RANGE = (1, 1000)
N_RANGE = (0, 999)
MATRICES_C = np.asarray([
    [[0, 1], [1, 0]], [[0, -1], [-1, 0]], [[0, 1], [-1, 0]],
    [[0, -1], [1, 0]], [[1, 0], [0, -1]], [[-1, 0], [0, 1]],
], dtype=float)
MATRICES_D = markov.ROT.astype(float)
SCHEDULE_DIAGNOSTICS = []


@lru_cache(maxsize=None)
def ramp_table(p, modulus):
    values = [(p + 4 + n * (n + 5) // 2) % modulus for n in range(p + 1)]
    while len(values) < N_RANGE[1] + 1:
        n = len(values)
        values.append((values[n - 1] + values[n - p - 1]) % modulus)
    return np.asarray(values, dtype=np.uint8)


def confirmation_streams(n, model_index, scene, population, batch):
    """Generate genuinely new CRN, A-key and N-key streams from the locked root."""
    model_name = exp.MODEL[model_index]
    source, model, physical_fn, _, ops = exp.old.backend(model_name)
    root = [*SEED_ROOT, model_index, scene, population, batch]
    physical = physical_fn(model, n, np.random.SeedSequence([*root, 0]))
    uniforms = np.random.default_rng(np.random.SeedSequence([*root, 1])).random((n, 150, 50))
    key_seeds = [np.random.SeedSequence([*root, 2, key_id]) for key_id in range(3)]
    draws = exp.old.make_key_draws(n, *key_seeds)
    negative_all = exp.old.matrices(draws, "negative_fixed")
    negative = negative_all[:, :, model.links[:, 1]]
    return source, model, physical, ops, uniforms, negative


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def chunks(n):
    return [(batch, min(CHUNK, n - batch * CHUNK))
            for batch in range((n + CHUNK - 1) // CHUNK)]


def key_schedule(n_paths, model_index, scene, population, batch, sender_indices, m):
    root = np.random.SeedSequence([*SEED_ROOT, model_index, scene, population, batch, 3])
    rng = np.random.default_rng(root)
    n_senders = len(sender_indices)
    p_draws = rng.integers(P_RANGE[0], P_RANGE[1] + 1,
                           size=(n_paths, 30, n_senders), dtype=np.int32)
    n_draws = rng.integers(N_RANGE[0], N_RANGE[1] + 1,
                           size=(n_paths, 150, n_senders), dtype=np.int32)
    codes = np.empty((n_paths, 150, n_senders), dtype=np.uint8)
    for block in range(30):
        start, stop = block * 5, min(block * 5 + 5, 150)
        for path in range(n_paths):
            for sender in range(n_senders):
                p = int(p_draws[path, block, sender])
                ns = n_draws[path, start:stop, sender]
                codes[path, start:stop, sender] = ramp_table(p, m)[ns]
    matrices = MATRICES_C if m == 6 else MATRICES_D
    return matrices[codes], {"p": p_draws, "n": n_draws, "code": codes}


def clopper_pearson(k, n, alpha=.05):
    lo = 0. if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1. if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return [lo, hi]


def empirical_entropy(values):
    counts = np.unique(values, return_counts=True)[1].astype(float)
    probabilities = counts / counts.sum()
    return float(-np.sum(probabilities * np.log2(probabilities)))


def run_arm(model_index, model, physical, ops, uniforms, negative_all, scene,
            population, batch, arm, threshold=None):
    model_name = exp.MODEL[model_index]
    source, _, _, common_g, _ = exp.old.backend(model_name)
    raw = physical.y[:, :, model.links[:, 1]]
    onset = markov.ONSETS[scene % 2] if population == 2 else 0
    stop = onset + 60 if population == 2 else 150
    codes = None
    schedule = None
    if arm == "A_no_repeat":
        key, codes = markov.quarter_keys(uniforms, True)
        key = key[:, :, model.links[:, 1]]
        codes = codes[:, :, model.links[:, 1]]
    elif arm == "C_baldoni_local":
        key, scheduled = key_schedule(len(raw), model_index, scene, population,
                                      batch, model.links[:, 1], 6)
        codes = scheduled["code"]
    elif arm == "D_four_state":
        key, scheduled = key_schedule(len(raw), model_index, scene, population,
                                      batch, model.links[:, 1], 4)
        codes = scheduled["code"]
    else:
        key = negative_all
    if population == 2 and codes is not None:
        m = 6 if arm == "C_baldoni_local" else 4
        for column, sender in enumerate(model.links[:, 1]):
            state = codes[:, :, column]
            counts = np.bincount(state.ravel(), minlength=m)
            transitions = np.bincount((state[:, :-1].ravel() * m + state[:, 1:].ravel()),
                                      minlength=m*m).reshape(m, m)
            longest = 1
            for path_codes in state:
                current = 1
                for tick in range(1, len(path_codes)):
                    current = current + 1 if path_codes[tick] == path_codes[tick - 1] else 1
                    longest = max(longest, current)
            SCHEDULE_DIAGNOSTICS.append({
                "model": model_name, "scene": scene, "batch": batch, "arm": arm,
                "schedule_seed_namespace": json.dumps(
                    SEED_ROOT + [model_index, scene, population, batch, 3]),
                "sender": int(sender), "codebook_size": m,
                "code_counts": json.dumps(counts.tolist()),
                "transition_counts": json.dumps(transitions.tolist()),
                "longest_repeat": longest,
                "p_unique_values": int(np.unique(schedule["p"][:, :, column]).size)
                    if schedule is not None else "",
                "p_min": int(schedule["p"][:, :, column].min()) if schedule is not None else "",
                "p_max": int(schedule["p"][:, :, column].max()) if schedule is not None else "",
                "p_plugin_empirical_entropy_bits": empirical_entropy(schedule["p"][:, :, column])
                    if schedule is not None else "",
                "n_unique_values": int(np.unique(schedule["n"][:, :, column]).size)
                    if schedule is not None else "",
                "n_min": int(schedule["n"][:, :, column].min()) if schedule is not None else "",
                "n_max": int(schedule["n"][:, :, column].max()) if schedule is not None else "",
                "n_plugin_empirical_entropy_bits": empirical_entropy(schedule["n"][:, :, column])
                    if schedule is not None else ""})
    delta = np.zeros_like(raw)
    if population == 2:
        fixture = source.rotated_raw_attack(model, markov.ANGLES[scene // 2])[0][50:110]
        delta[:, onset:stop] = (key[:, onset:stop] @ fixture[None, ..., None])[..., 0]
    score = exp.receiver.matched(raw + delta, key, ops)
    if threshold is None:
        return score[:, 5:].max(axis=(1, 2))
    gate = score > threshold
    if population == 1:
        fwer = gate[:, 5:].any(axis=(1, 2))
        world = common_g(model, physical, delta, sender_packets=physical.y,
                         gate_override=gate)
        error = np.sum((world.post - physical.x[:, :, None]) ** 2, axis=-1)
        return fwer.astype(np.uint8), error[:, 20:, model.receiver_ids].mean(axis=(1, 2))
    early = gate[:, onset:onset + 3].any(axis=1).astype(np.uint8)
    world = common_g(model, physical, delta, sender_packets=physical.y,
                     gate_override=gate)
    error = np.sum((world.post - physical.x[:, :, None]) ** 2, axis=-1)
    attack = error[:, onset:stop, model.receiver_ids].mean(axis=(1, 2))
    recovery = error[:, stop:, model.receiver_ids].mean(axis=(1, 2))
    late = np.zeros(len(raw), dtype=np.uint8)
    for path in range(len(raw)):
        for edge in range(6):
            hit = np.flatnonzero(gate[path, onset:stop, edge])
            if hit.size:
                first = onset + int(hit[0])
                later = np.arange(first + 1, stop)
                accepted = later[~gate[path, later, edge]]
                late[path] |= int(np.any(np.linalg.norm(delta[path, accepted, edge], axis=1) >= 100))
    return {"early_link": early, "attack_mse": attack,
            "recovery_mse": recovery, "late_path": late,
            "prior_alarm": gate[:, :onset].any(axis=(1, 2)).astype(np.uint8)}


def calibrate_and_holdout(model_index):
    model_name = exp.MODEL[model_index]
    model = exp.old.backend(model_name)[1]
    tags = list(HEALTH_ARMS) if model_index == 0 else ["A_no_repeat", "D_four_state"]
    maxima = {arm: [] for arm in tags}
    for batch, size in chunks(CAL_N):
        _, _, physical, ops, uniforms, negative = confirmation_streams(
            size, model_index, 0, 0, batch)
        for arm in tags:
            values = run_arm(model_index, model, physical, ops, uniforms, negative,
                             0, 0, batch, arm)
            maxima[arm].extend(values.tolist())
    rank = int(np.ceil((CAL_N + 1) * .95))
    thresholds = {arm: float(np.sort(maxima[arm])[rank - 1]) for arm in tags}
    counts, losses = {arm: 0 for arm in tags}, {arm: [] for arm in tags}
    for batch, size in chunks(HOLDOUT_N):
        _, _, physical, ops, uniforms, negative = confirmation_streams(
            size, model_index, 0, 1, batch)
        for arm in tags:
            fwer, mse = run_arm(model_index, model, physical, ops, uniforms, negative,
                                0, 1, batch, arm, thresholds[arm])
            counts[arm] += int(fwer.sum())
            losses[arm].extend(mse.tolist())
    report = {arm: {"events": counts[arm], "n": HOLDOUT_N,
                    "fwer": counts[arm] / HOLDOUT_N,
                    "ci95": clopper_pearson(counts[arm], HOLDOUT_N),
                    "health_mse": float(np.mean(losses[arm]))} for arm in tags}
    print("confirmation health complete", model_name, flush=True)
    return thresholds, report


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lock_path = OUT.parent / "BALDONI_CONFIRM_LOCK_V10.json"
    if not lock_path.exists():
        raise FileNotFoundError("Confirmation lock must be created and committed before execution.")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    if lock["status"] != "LOCKED_preconfirmation":
        raise ValueError("Confirmation lock status is not LOCKED_preconfirmation")
    current_commit = subprocess.check_output(["git", "rev-parse", "HEAD"],
                                             cwd=OUT.parent.parent.parent, text=True,
                                             encoding="utf-8").strip()
    current_branch = subprocess.check_output(["git", "branch", "--show-current"],
                                             cwd=OUT.parent.parent.parent, text=True,
                                             encoding="utf-8").strip()
    current_parent = subprocess.check_output(["git", "rev-parse", "HEAD^"],
                                              cwd=OUT.parent.parent.parent, text=True,
                                              encoding="utf-8").strip()
    if current_parent != lock["freeze_commit"] or current_branch != lock["branch"]:
        raise ValueError("Current checkout differs from the committed execution lock")
    git_status = subprocess.check_output(["git", "status", "--porcelain"],
                                         cwd=OUT.parent.parent.parent, text=True,
                                         encoding="utf-8").strip()
    if git_status:
        raise ValueError("Working tree must be clean at confirmation execution")
    lock_relative = (OUT.parent / "BALDONI_CONFIRM_LOCK_V10.json").relative_to(
        OUT.parent.parent.parent).as_posix()
    committed_lock = subprocess.check_output(["git", "show", f"HEAD:{lock_relative}"],
                                             cwd=OUT.parent.parent.parent)
    working_lock_lf = lock_path.read_bytes().replace(b"\r\n", b"\n")
    committed_lock_lf = committed_lock.replace(b"\r\n", b"\n")
    if hashlib.sha256(committed_lock_lf).hexdigest() != hashlib.sha256(working_lock_lf).hexdigest():
        raise ValueError("Working confirmation lock differs from committed lock blob")
    if sys.version != lock["python_version"]:
        raise ValueError("Python runtime differs from the locked version")
    if lock["protocol_sha256"] != sha(OUT.parent / "BALDONI_W5_CONFIRM_PROTOCOL_V10_20261129.md"):
        raise ValueError("Protocol hash differs from the preconfirmation lock")
    if lock["runner_sha256"] != sha(Path(__file__)):
        raise ValueError("Runner hash differs from the preconfirmation lock")
    if lock["summary_sha256"] != sha(Path(__file__).with_name("summarize_baldoni_w5_confirmation_v10.py")):
        raise ValueError("Summary script hash differs from the preconfirmation lock")
    if lock["audit_sha256"] != sha(Path(__file__).with_name("audit_baldoni_confirmation_runner_v10.py")):
        raise ValueError("A regression audit script hash differs from the preconfirmation lock")
    if lock["pendubot_verification_sha256"] != sha(PENDUBOT):
        raise ValueError("Pendubot verification receipt differs from the preconfirmation lock")
    if lock["codebook_receipt_sha256"] != sha(CODEBOOK_RECEIPT):
        raise ValueError("W5 codebook receipt differs from the preconfirmation lock")
    audit_receipt = json.loads((OUT.parent / "BALDONI_CONFIRM_A_REGRESSION_V10.json").read_text())
    if audit_receipt["status"] != "PASS_confirmation_A_old_W5_regression":
        raise ValueError("A old-W5 regression gate did not pass")
    if lock["A_regression_receipt_sha256"] != sha(OUT.parent / "BALDONI_CONFIRM_A_REGRESSION_V10.json"):
        raise ValueError("A regression receipt differs from the preconfirmation lock")
    if lock["failed_namespace30_receipt_sha256"] != sha(OUT.parent / "FAILED_NAMESPACE30_RECEIPT.json"):
        raise ValueError("Failed namespace 30 exclusion manifest differs from lock")
    if lock["failed_namespace31_receipt_sha256"] != sha(OUT.parent / "FAILED_NAMESPACE31_RECEIPT.json"):
        raise ValueError("Failed namespace 31 exclusion manifest differs from lock")
    failed_manifest = json.loads((OUT.parent / "FAILED_NAMESPACE30_RECEIPT.json").read_text())
    if failed_manifest["status"] != "FAILED_execution_metadata_path_index":
        raise ValueError("Prior namespace 30 is not marked failed")
    failed_dir = OUT.parent / "confirm_20261129_failed_path_index"
    for filename, metadata in failed_manifest["files"].items():
        failed_path = failed_dir / filename
        if not failed_path.is_file() or sha(failed_path) != metadata["sha256"]:
            raise ValueError(f"Failed namespace 30 artifact changed: {filename}")
    failed31_manifest = json.loads((OUT.parent / "FAILED_NAMESPACE31_RECEIPT.json").read_text())
    if failed31_manifest["status"] != "FAILED_confirmation_summary_aggregation":
        raise ValueError("Prior namespace 31 is not marked failed")
    failed31_dir = OUT.parent / "confirm_20261129_failed_summary_v2"
    for filename, metadata in failed31_manifest["files"].items():
        failed_path = failed31_dir / filename
        if not failed_path.is_file() or sha(failed_path) != metadata["sha256"]:
            raise ValueError(f"Failed namespace 31 artifact changed: {filename}")
    if lock["failed_namespace32_receipt_sha256"] != sha(OUT.parent / "FAILED_NAMESPACE32_RECEIPT.json"):
        raise ValueError("Failed namespace 32 exclusion manifest differs from lock")
    if lock["failed_namespace33_receipt_sha256"] != sha(OUT.parent / "FAILED_NAMESPACE33_RECEIPT.json"):
        raise ValueError("Failed namespace 33 exclusion manifest differs from lock")
    if lock["failed_namespace39_receipt_sha256"] != sha(OUT.parent / "FAILED_NAMESPACE39_RECEIPT.json"):
        raise ValueError("Failed namespace 39 exclusion manifest differs from lock")
    failed39 = json.loads((OUT.parent / "FAILED_NAMESPACE39_RECEIPT.json").read_text(encoding="utf-8"))
    if (failed39["status"] != "FAILED_confirmation_runner_unbound_local_path" or
        failed39["random_stream_consumed"] is not True or
        failed39["namespace_split"] != 39):
        raise ValueError("Namespace 39 exclusion record differs from the locked scope")
    if lock["reserved_namespace_note_sha256"] != sha(OUT.parent / "RESERVED_NAMESPACE_NOTE_20261129.json"):
        raise ValueError("Reserved namespace note differs from lock")
    reserved_note = json.loads((OUT.parent / "RESERVED_NAMESPACE_NOTE_20261129.json").read_text(encoding="utf-8"))
    if reserved_note["status"] != "RESERVED_NOT_RUN" or reserved_note["namespaces"] != [34, 35, 36, 37]:
        raise ValueError("Reserved namespace note content differs from lock scope")
    failed32_manifest = json.loads((OUT.parent / "FAILED_NAMESPACE32_RECEIPT.json").read_text())
    if failed32_manifest["status"] != "FAILED_confirmation_summary_integrity":
        raise ValueError("Prior namespace 32 is not marked failed")
    failed32_dir = OUT.parent / "confirm_20261129_failed_analysis_v3"
    for filename, metadata in failed32_manifest["files"].items():
        failed_path = failed32_dir / filename
        if not failed_path.is_file() or sha(failed_path) != metadata["sha256"]:
            raise ValueError(f"Failed namespace 32 artifact changed: {filename}")
    failed33_manifest = json.loads((OUT.parent / "FAILED_NAMESPACE33_RECEIPT.json").read_text())
    if failed33_manifest["status"] != "FAILED_confirmation_summary_lock_hash":
        raise ValueError("Prior namespace 33 is not marked failed")
    failed33_dir = OUT.parent / "confirm_20261129_failed_summary_v4"
    for filename, metadata in failed33_manifest["files"].items():
        failed_path = failed33_dir / filename
        if not failed_path.is_file() or sha(failed_path) != metadata["sha256"]:
            raise ValueError(f"Failed namespace 33 artifact changed: {filename}")
    if lock["W5_RUN_sha256"] != sha(W5 / "RUN.json"):
        raise ValueError("W5 source RUN differs from the preconfirmation lock")
    if lock["namespace_split"] != CONFIRM_SPLIT or lock["seed_root"] != SEED_ROOT:
        raise ValueError("Confirmation namespace differs from lock")
    if (lock["attack_paths_per_cell"] != ATTACK_N or
        lock["schedule_batches_per_cell"] != ATTACK_N // CHUNK or
        lock["paths_per_batch"] != CHUNK or
        lock["calibration_paths_per_arm"] != CAL_N or
        lock["holdout_paths_per_arm"] != HOLDOUT_N or
        lock["health_order_statistic_rank_1_based"] != int(np.ceil((CAL_N + 1) * .95)) or
        lock["health_max_score_ticks_zero_based"] != [5, 149] or
        lock["alarm_comparison"] != "strict score > calibrated threshold" or
        lock["health_fairness"]["target_fwer"] != .05 or
        lock["health_fairness"]["acceptable_point_range"] != [.04, .06] or
        lock["health_fairness"]["A_vs_C_absolute_point_difference_max"] != .01 or
        lock["p_range"] != list(P_RANGE) or lock["n_range_local_adapter"] != list(N_RANGE)):
        raise ValueError("Confirmation sample or scheduler settings differ from lock")
    if OUT.exists() and any(OUT.iterdir()):
        raise FileExistsError("Confirmation output directory already contains files")
    OUT.mkdir(parents=True, exist_ok=True)
    pdf = json.loads((OUT.parent / "BALDONI_PENDUBOT_VERIFICATION.json").read_text())
    thresholds, health = {}, {}
    for mi in range(2):
        thresholds[exp.MODEL[mi]], health[exp.MODEL[mi]] = calibrate_and_holdout(mi)
    path_rows, scene_rows = [], []
    for mi, model_name in enumerate(exp.MODEL):
        model = exp.old.backend(model_name)[1]
        arms = ["A_no_repeat", "D_four_state"] + (["C_baldoni_local"] if mi == 0 else [])
        arms += ["negative_reference"] if mi == 0 else []
        for scene in range(6):
            values = {arm: {"early_link": [], "attack_mse": [], "recovery_mse": [],
                            "late_path": [], "prior_alarm": []} for arm in arms}
            for batch, size in chunks(ATTACK_N):
                _, _, physical, ops, uniforms, negative = confirmation_streams(
                    size, mi, scene, 2, batch)
                for arm in arms:
                    result = run_arm(mi, model, physical, ops, uniforms, negative,
                                     scene, 2, batch, arm, thresholds[model_name][arm])
                    for endpoint, data in result.items():
                        values[arm][endpoint].extend(data.tolist())
            scene_arms = {}
            for arm in arms:
                data = {key: np.asarray(value) for key, value in values[arm].items()}
                scene_arms[arm] = {
                    "early_path": data["early_link"].mean(axis=1),
                    "early_link": data["early_link"].astype(bool),
                    "attack_mse": data["attack_mse"],
                    "recovery_mse": data["recovery_mse"],
                    "late_path": data["late_path"].astype(float),
                    "prior_alarm": data["prior_alarm"].astype(float)}
                for path_id in range(ATTACK_N):
                    path_rows.append({"dynamics": model_name, "scene": scene,
                                      "path_id": path_id, "arm": arm,
                                      "early_link_rate": float(scene_arms[arm]["early_path"][path_id]),
                                      "early_link_mask_json": json.dumps(data["early_link"][path_id].astype(int).tolist()),
                                      "attack_mse": float(data["attack_mse"][path_id]),
                                      "recovery_mse": float(data["recovery_mse"][path_id]),
                                      "late_path": int(data["late_path"][path_id]),
                                      "prior_alarm": int(data["prior_alarm"][path_id]),
                                      "registered_tail": 0,
                                      "registered_tail_evaluable": int(mi == 0),
                                      "schedule_batch": path_id // CHUNK,
                                      "schedule_seed_namespace": json.dumps(
                                          SEED_ROOT + [mi, scene, 2, path_id // CHUNK, 3])})
            # Keep negative reference only for paired registered-tail classification.
            if mi == 0:
                ref = scene_arms["negative_reference"]["attack_mse"]
                for arm in ARMS:
                    tail = ((scene_arms[arm]["attack_mse"] > 1.) &
                            (scene_arms[arm]["attack_mse"] >= 10 * ref))
                    block_start = len(path_rows) - len(arms) * ATTACK_N
                    arm_offset = arms.index(arm) * ATTACK_N
                    for local_path, value in enumerate(tail):
                        path_rows[block_start + arm_offset + local_path]["registered_tail"] = int(value)
            scene_rows.append({"dynamics": model_name, "scene": scene, **scene_arms})
            print("confirmation attack complete", model_name, scene, flush=True)
    expected_path_ids = set(range(ATTACK_N))
    for model_name in exp.MODEL:
        scene_arms = ARMS if model_name == "unstable" else ("A_no_repeat", "D_four_state")
        for scene in range(6):
            for arm in scene_arms + (("negative_reference",) if model_name == "unstable" else ()):
                selected = [row for row in path_rows if row["dynamics"] == model_name and
                            int(row["scene"]) == scene and row["arm"] == arm]
                ids = [int(row["path_id"]) for row in selected]
                if len(ids) != ATTACK_N or set(ids) != expected_path_ids:
                    raise AssertionError((model_name, scene, arm, len(ids), ids[:4]))
                for row in selected:
                    path_id = int(row["path_id"])
                    batch = path_id // CHUNK
                    namespace = json.loads(row["schedule_seed_namespace"])
                    if int(row["schedule_batch"]) != batch:
                        raise AssertionError((model_name, scene, arm, path_id, "batch id"))
                    if namespace != SEED_ROOT + [0 if model_name == "unstable" else 1,
                                                  scene, 2, batch, 3]:
                        raise AssertionError((model_name, scene, arm, path_id, "schedule namespace"))
    # A second explicit ID audit is performed before any output file is written.
    for row in path_rows:
        path_id = int(row["path_id"])
        if int(row["schedule_batch"]) != path_id // CHUNK:
            raise AssertionError((row["dynamics"], row["scene"], row["arm"], path_id, "schedule batch"))
    path_file = OUT / "BALDONI_W5_CONFIRM_PATHS.csv"
    with path_file.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(path_rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(path_rows)
    with (OUT / "BALDONI_W5_CONFIRM_HEALTH.csv").open("w", encoding="utf-8", newline="") as stream:
        health_rows = [{"dynamics": m, "arm": a, **v}
                       for m, arms in health.items() for a, v in arms.items()]
        writer = csv.DictWriter(stream, fieldnames=list(health_rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(health_rows)
    receipt = {"status": "PASS_independent_Baldoni_W5_confirmation_run",
               "namespace_split": CONFIRM_SPLIT, "seed_root": SEED_ROOT,
               "protocol_sha256": sha(OUT.parent / "BALDONI_W5_CONFIRM_PROTOCOL_V10_20261129.md"),
               "lock_sha256": sha(lock_path), "runner_sha256": sha(Path(__file__)),
        "failed_namespace30_receipt_sha256": sha(OUT.parent / "FAILED_NAMESPACE30_RECEIPT.json"),
               "failed_namespace31_receipt_sha256": sha(OUT.parent / "FAILED_NAMESPACE31_RECEIPT.json"),
               "failed_namespace32_receipt_sha256": sha(OUT.parent / "FAILED_NAMESPACE32_RECEIPT.json"),
               "failed_namespace33_receipt_sha256": sha(OUT.parent / "FAILED_NAMESPACE33_RECEIPT.json"),
               "failed_namespace39_receipt_sha256": sha(OUT.parent / "FAILED_NAMESPACE39_RECEIPT.json"),
               "paper_pdf_sha256": pdf["paper_pdf_sha256"],
               "W5_original_RUN_sha256": sha(W5 / "RUN.json"),
               "new_attack_paths_per_scene": ATTACK_N,
               "new_healthy_calibration_paths_per_model_arm": CAL_N,
               "new_healthy_holdout_paths_per_model_arm": HOLDOUT_N,
               "schedule_batches_per_attack_scene": ATTACK_N // CHUNK,
               "random_stream_ids": {"physical": 0, "A_uniforms": 1,
                                     "negative_reference_keys": 2, "C_D_p_n_schedule": 3},
               "scheduler": {"p_range": list(P_RANGE), "p_refresh_ticks": 5,
                             "n_range_local_adapter": list(N_RANGE), "n_refresh_ticks": 1,
                             "C_D_share_p_n_within_sender": True,
                             "C_modulus": 6, "D_modulus": 4},
               "health_threshold_order_statistic_rank_1_based": int(np.ceil((CAL_N + 1) * .95)),
               "schedule_diagnostics_rows": len(SCHEDULE_DIAGNOSTICS),
               "schedule_diagnostics_sha256": None,
               "thresholds": thresholds,
               "health": health,
               "path_file_sha256": sha(path_file),
               "health_file_sha256": sha(OUT / "BALDONI_W5_CONFIRM_HEALTH.csv"),
               "interpretation": "New namespace 40 confirmation. Only unstable A-C is the primary comparison; stable C is excluded because source feasibility premise fails. A-D is a mechanism secondary; stable A-D is descriptive."}
    schedule_file = OUT / "BALDONI_W5_CONFIRM_SCHEDULE_DIAGNOSTICS.csv"
    with schedule_file.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(SCHEDULE_DIAGNOSTICS[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(SCHEDULE_DIAGNOSTICS)
    receipt["schedule_diagnostics_sha256"] = sha(schedule_file)
    (OUT / "BALDONI_W5_CONFIRM_RECEIPT.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": receipt["status"], "health": health,
                      "paths": len(path_rows), "schedule_rows": len(SCHEDULE_DIAGNOSTICS)}, indent=2))


if __name__ == "__main__":
    main()
