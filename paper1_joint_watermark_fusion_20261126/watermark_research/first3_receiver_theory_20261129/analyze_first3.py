"""Deterministic first-three-report theory audit on the frozen W5 receiver.

No new physical samples or thresholds are generated. The only physical samples
replayed are the first 32 paths of each already-open W5 split-16 scene.
"""
import csv
import hashlib
import inspect
import itertools
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.dont_write_bytecode = True

import numpy as np
import scipy
from scipy.linalg import cholesky, eigh, solve_triangular
from scipy.optimize import brentq
from scipy.stats import ncx2

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
DEFAULT_W5 = REPO.parent / "paperlast-watermark-w1"
W5_ROOT = Path(os.environ.get("W5_ROOT", str(DEFAULT_W5))).resolve()
BASE = W5_ROOT / "paper1_watermark_early_detection_20261125"
COMP = BASE / "comparators"
sys.path.insert(0, str(COMP))
import experiment as exp
import rotation_markov as markov
from matched_glrt import build_sender_geometry

ANGLES = (0.0, -45.0, 45.0)
ONSETS = (50, 65)
ROTATIONS = exp.ROTATION
SPLIT40 = HERE.parent / "confirm_20261129_v10"
RELATIVE_MISMATCH_LEVELS = (0.0, 0.01, 0.02, 0.05)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def read_csv(path):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(name, rows):
    with (HERE / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_json(name, value):
    (HERE / name).write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8", newline="\n")


def independent_difference_geometry(model, sender):
    """Build a separate 14-coordinate whitening without using frozen Z or W."""
    h = model.H[sender]
    d = h @ model.A @ np.linalg.inv(h)
    r = model.R[sender]
    q_report = h @ model.Q @ h.T
    difference = np.zeros((14, 16))
    covariance = np.zeros((14, 14))
    for step in range(7):
        difference[2*step:2*step+2, 2*step:2*step+2] = -d
        difference[2*step:2*step+2, 2*step+2:2*step+4] = np.eye(2)
        covariance[2*step:2*step+2, 2*step:2*step+2] = q_report + r + d @ r @ d.T
        if step < 6:
            covariance[2*step:2*step+2, 2*step+2:2*step+4] = -r @ d.T
            covariance[2*step+2:2*step+4, 2*step:2*step+2] = -d @ r
    factor = cholesky(covariance, lower=True)
    return solve_triangular(factor, difference, lower=True), difference, covariance


def raw_design(dynamics, codes, onset_offset):
    raw = np.zeros((16, 2))
    for lag, code in enumerate(codes):
        index = onset_offset + lag
        raw[2*index:2*index+2] = ROTATIONS[code] @ np.linalg.matrix_power(dynamics, lag)
    return raw


def true_projector(design):
    u, singular, _ = np.linalg.svd(design, full_matrices=False)
    rank = int(np.count_nonzero(singular > singular[0] * 1e-10))
    return u[:, :rank] @ u[:, :rank].T, rank, singular


def direct_scores(reports, keys, dynamics, whitening):
    """Eight explicit suffix regressions in independently whitened coordinates."""
    record = whitening @ reports.reshape(16)
    values = []
    for onset in range(8):
        design = np.zeros((16, 2))
        for position in range(onset, 8):
            design[2*position:2*position+2] = (
                keys[position] @ np.linalg.matrix_power(dynamics, position-onset))
        white = whitening @ design
        fitted = white @ np.linalg.lstsq(white, record, rcond=1e-10)[0]
        values.append(float(fitted @ fitted))
    return np.asarray(values)


def numerical_kernel_rank(model, sender, whitening, codes):
    """Check the compiled kernel's actual rank tolerance on the true suffix."""
    u = np.zeros((14, 2))
    size_bound = 0.0
    for position in range(7, 4, -1):
        block = whitening[:, 2*position:2*position+2]
        ha = ROTATIONS[codes[position-5]] @ model.H[sender] @ np.linalg.matrix_power(model.A, position)
        u += block @ ha
        size_bound += np.linalg.norm(block) * np.linalg.norm(ha)
    gram = u.T @ u
    uu, uv, vv = gram[0, 0], gram[0, 1], gram[1, 1]
    top = (uu + vv + np.hypot(uu-vv, 2*uv)) / 2
    pivot = u[:, 0] if uu >= vv else u[:, 1]
    other = u[:, 1] if uu >= vv else u[:, 0]
    norm = float(pivot @ pivot)
    perpendicular = other - (uv / norm) * pivot
    floor2 = 1e-24 * size_bound**2
    rank2 = top > floor2 and norm * float(perpendicular @ perpendicular) > max(1e-20*top, floor2)*top
    return bool(rank2)


def main():
    w5_run = read_json(COMP / "markov_confirm/RUN.json")
    split40 = read_json(SPLIT40 / "BALDONI_W5_CONFIRM_RECEIPT.json")
    transfer_folder = COMP / "transfer_validation/confirm"
    transfer_run = read_json(transfer_folder / "RUN.json")
    source_checks = {}
    for name, expected in w5_run["identity"]["source_sha256"].items():
        path = COMP / name if (COMP / name).exists() else BASE / name
        actual = sha(path)
        if actual != expected:
            raise AssertionError((name, "W5 source hash mismatch"))
        source_checks[str(path.relative_to(W5_ROOT))] = actual
    source_files = [
        BASE / "matched_glrt.py", BASE / "study.py",
        COMP / "markov_confirm/RUN.json", COMP / "MECHANISM_AND_THEORY_ZH.md",
        SPLIT40 / "BALDONI_W5_CONFIRM_RECEIPT.json",
        SPLIT40 / "BALDONI_W5_CONFIRM_PATHS.csv",
        transfer_folder / "RUN.json",
    ]
    for name, expected in transfer_run["identity"]["sources"].items():
        source_path = (COMP / "transfer_validation" / name).resolve()
        if sha(source_path) != expected:
            raise AssertionError((name, "Transfer source hash mismatch"))
        source_checks[str(source_path.relative_to(W5_ROOT))] = expected
    if sha(SPLIT40 / "BALDONI_W5_CONFIRM_PATHS.csv") != split40["path_file_sha256"]:
        raise AssertionError("split40 path data differs from its receipt")
    split40_rows = read_csv(SPLIT40 / "BALDONI_W5_CONFIRM_PATHS.csv")
    pair_rows = read_csv(REPO / "paper1_joint_watermark_fusion_20261126/class_weight_development/window_corrected_paired.csv")
    corrected = next(row for row in pair_rows if (
        row["group"], row["comparison"], row["metric"]) ==
        ("primary", "T_minus_unified", "burst_active"))
    write_json("REPORT_CORRECTION.json", {
        "source_csv_sha256": sha(REPO / "paper1_joint_watermark_fusion_20261126/class_weight_development/window_corrected_paired.csv"),
        "source_row": corrected,
        "correct_display": "+0.04243 [-0.00424, +0.08726]",
        "reason": "Correct headline sign and interval, and round both locations directly from the CSV.",
        "data_use": "Existing development results, no recomputation of physical paths."
    })

    timing_rows = []
    for onset in ONSETS:
        for count in (1, 2, 3):
            tick = onset + count - 1
            window_start = tick - 7
            timing_rows.append({
                "onset_zero_based": onset, "attack_report_number": count,
                "report_timestamp": tick, "alarm_timestamp": tick,
                "raw_window_start": window_start, "raw_window_end": tick,
                "healthy_positions_zero_based": json.dumps(list(range(8-count))),
                "attacked_positions_zero_based": json.dumps(list(range(8-count, 8))),
                "candidate_onsets": json.dumps(list(range(window_start, tick+1))),
                "true_onset_offset": 8-count, "true_template_in_scan": True,
                "raw_dimension": 16, "overlap_residual_dimension": 32, "white_rank": 14,
                "estimator_order": "Current packet -> score -> gate -> estimator update",
            })
    write_csv("TIMING_AND_TEMPLATES.csv", timing_rows)

    margins, transition_rows, probability_rows, robust_rows, audit_rows = [], [], [], [], []
    first123_rows = []
    geometry_arrays = {}
    maximum_checks = {
        "independent_information_matrix_error": 0.0,
        "whitened_noise_covariance_error": 0.0,
        "signal_projection_error": 0.0,
        "direct_score_absolute_error": 0.0,
        "direct_score_relative_error": 0.0,
        "compiled_true_suffix_projector_error": 0.0,
        "fixture_dynamic_error": 0.0,
        "compressed_pair_energy_excess": 0.0,
        "mismatch_bound_excess": 0.0,
    }
    rank_checks = 0
    replay_score_count = 0
    future_checks = 0
    empirical_lookup = {}
    for model_index, name in enumerate(exp.MODEL):
        source, model, _, _, ops = exp.old.backend(name)
        source_files.extend([Path(inspect.getsourcefile(source.rotated_raw_attack)),
                             Path(inspect.getsourcefile(exp.old.backend(name)[2]))])
        thresholds = {
            "W5_split16": float(w5_run["thresholds"][name]["quarter_no_repeat_exact"]["threshold"]),
            "Baldoni_split40": float(split40["thresholds"][name]["A_no_repeat"]),
            "Transfer_split22": float(transfer_run["thresholds"][name]["no_repeat_exact"]["threshold"]),
        }
        fixtures = {angle: source.rotated_raw_attack(model, angle)[0][50:110] for angle in ANGLES}
        geometry_arrays[f"{name}_fixture_first3"] = np.stack([fixtures[a][:3] for a in ANGLES])
        geometry_arrays[f"{name}_A"] = model.A
        geometry_arrays[f"{name}_Q"] = model.Q
        geometry_arrays[f"{name}_links"] = model.links
        sender_info = []
        for edge, (receiver, sender) in enumerate(model.links):
            sender = int(sender)
            h = model.H[sender]
            d = h @ model.A @ np.linalg.inv(h)
            geometry = build_sender_geometry(model, sender)
            frozen_white = geometry.whitening_map
            white, difference, covariance = independent_difference_geometry(model, sender)
            information_error = np.max(np.abs(white.T @ white - frozen_white.T @ frozen_white))
            maximum_checks["independent_information_matrix_error"] = max(
                maximum_checks["independent_information_matrix_error"], float(information_error))
            covariance_error = np.max(np.abs(
                frozen_white @ geometry.covariance_raw @ frozen_white.T - np.eye(14)))
            maximum_checks["whitened_noise_covariance_error"] = max(
                maximum_checks["whitened_noise_covariance_error"], float(covariance_error))
            assert information_error < 2e-9 and covariance_error < 2e-9
            sender_info.append((sender, d, white, frozen_white))
            for label, array in (
                ("H", h), ("R", model.R[sender]), ("D", d), ("W", frozen_white),
                ("difference_W", white), ("difference_map", difference),
                ("difference_covariance", covariance),
            ):
                geometry_arrays[f"{name}_e{edge}_{label}"] = array
            energy3 = sum(np.linalg.matrix_power(d, t).T @ np.linalg.matrix_power(d, t)
                          for t in range(3))
            energy2 = np.eye(2) + d.T @ d
            for count in (1, 2, 3):
                minimum_m = np.inf
                ranks = []
                for codes in itertools.product(range(4), repeat=count):
                    if any(a == b for a,b in zip(codes, codes[1:])):
                        continue
                    design = frozen_white @ raw_design(d, codes, 8-count)
                    _, rank, singular = true_projector(design)
                    ranks.append(rank)
                    minimum_m = min(minimum_m, float(singular[-1]))
                first123_rows.append({
                    "model":name,"sender_one_based":sender+1,
                    "attack_report_number":count,"true_offset":8-count,
                    "legal_suffix_count":len(ranks),"minimum_rank":min(ranks),
                    "maximum_rank":max(ranks),"uniform_sigma_min":minimum_m,
                    "uniform_lambda_per_onset_energy":minimum_m**2,
                })
            v2 = h @ model.Q @ h.T + model.R[sender] + d @ model.R[sender] @ d.T
            gamma2 = min(float(eigh(
                (ROTATIONS[b]@d-d@ROTATIONS[a]).T @ np.linalg.solve(v2, ROTATIONS[b]@d-d@ROTATIONS[a]),
                energy2, eigvals_only=True)[0])
                for a in range(4) for b in range(4) if a != b)
            by_family = {"no_repeat": [], "iid_support": []}
            for codes in itertools.product(range(4), repeat=3):
                raw = raw_design(d, codes, 5)
                design = frozen_white @ raw
                projector, rank, singular = true_projector(design)
                assert rank == 2
                gram = design.T @ design
                m = float(singular[-1])
                eta = float(eigh(gram, energy3, eigvals_only=True)[0])
                # Error map for v1=Dv0+e0, v2=Dv1+e1.
                perturbation = np.zeros((16, 4))
                perturbation[12:14, :2] = ROTATIONS[codes[1]]
                perturbation[14:16, :2] = ROTATIONS[codes[2]] @ d
                perturbation[14:16, 2:] = ROTATIONS[codes[2]]
                projected_error_map = projector @ frozen_white @ perturbation
                error_norm = float(np.linalg.norm(projected_error_map, 2))
                projection_error = float(np.linalg.norm(projector @ design - design))
                maximum_checks["signal_projection_error"] = max(
                    maximum_checks["signal_projection_error"], projection_error)
                allowed = codes[0] != codes[1] and codes[1] != codes[2]
                record = {
                    "model": name, "sender_zero_based": sender, "sender_one_based": sender+1,
                    "codes": json.dumps(codes), "no_repeat_allowed": allowed,
                    "true_template_rank": rank, "m3_sigma_min": m,
                    "m3_squared": m*m, "eta3_input_energy": eta,
                    "projected_error_operator_norm": error_norm,
                }
                transition_rows.append(record)
                internal = {"codes": codes, "m": m, "eta": eta, "G": gram,
                            "b": error_norm, "P": projector, "B": projected_error_map,
                            "X": design}
                by_family["iid_support"].append(internal)
                if allowed:
                    by_family["no_repeat"].append(internal)
                    assert numerical_kernel_rank(model, sender, frozen_white, codes)
                    rank_checks += 1
                    compiled_design = frozen_white @ np.vstack([
                        np.zeros((10, 2)),
                        *[ROTATIONS[code] @ h @ np.linalg.matrix_power(model.A, 5+lag)
                          for lag, code in enumerate(codes)]])
                    compiled_projector = true_projector(compiled_design)[0]
                    maximum_checks["compiled_true_suffix_projector_error"] = max(
                        maximum_checks["compiled_true_suffix_projector_error"],
                        float(np.linalg.norm(compiled_projector-projector)))
                    for angle in ANGLES:
                        v = fixtures[angle][0, edge]
                        actual = fixtures[angle][:3, edge]
                        nominal = np.asarray([np.linalg.matrix_power(d,t)@v for t in range(3)])
                        maximum_checks["fixture_dynamic_error"] = max(
                            maximum_checks["fixture_dynamic_error"], float(np.max(np.abs(actual-nominal))))
                        pair_energy = gamma2 * (np.linalg.norm(d@v)**2 + np.linalg.norm(d@d@v)**2)
                        lam = float(v @ gram @ v)
                        maximum_checks["compressed_pair_energy_excess"] = max(
                            maximum_checks["compressed_pair_energy_excess"], pair_energy-lam)
            allowed_items = by_family["no_repeat"]
            m3 = min(item["m"] for item in allowed_items)
            b3 = max(item["b"] for item in allowed_items)
            norm_d = float(np.linalg.norm(d, 2))
            relative_limit = brentq(
                lambda eps: m3-b3*(eps*norm_d)*np.sqrt(1+(norm_d+eps*norm_d)**2), 0.0, 10.0)
            required_lambda99 = brentq(
                lambda lam: ncx2.cdf(thresholds["W5_split16"], 2, lam)-0.01, 0.0, 1000.0)
            margins.append({
                "model": name, "receiver_one_based": int(receiver)+1,
                "sender_zero_based": sender, "sender_one_based": sender+1,
                "m3_sigma_min": m3, "m3_squared": m3*m3,
                "eta3_input_energy": min(item["eta"] for item in allowed_items),
                "iid_support_m3_squared": min(item["m"]**2 for item in by_family["iid_support"]),
                "gamma2_legacy": gamma2, "b3_projected_error_norm": b3,
                "stacked_error_relative_positive_limit": m3/b3,
                "relative_dynamics_positive_limit": relative_limit,
                "onset_amplitude_required_for_uniform99_W5": np.sqrt(required_lambda99)/m3,
            })
            for angle in ANGLES:
                v = fixtures[angle][0, edge]
                norm_v = float(np.linalg.norm(v))
                lambdas = np.asarray([float(v @ item["G"] @ v) for item in allowed_items])
                pair_lam = gamma2*(np.linalg.norm(d@v)**2+np.linalg.norm(d@d@v)**2)
                for dataset, tau in thresholds.items():
                    probability_rows.append({
                        "dataset": dataset, "model": name, "sender_zero_based": sender,
                        "sender_one_based": sender+1, "angle_degrees": angle,
                        "threshold": tau, "onset_amplitude": norm_v,
                        "lambda_uniform_direction": m3*m3*norm_v*norm_v,
                        "lambda_registered_direction_worst_key": float(lambdas.min()),
                        "lambda_legacy_last_pair": pair_lam,
                        "miss_upper_uniform_direction": float(ncx2.cdf(tau, 2, m3*m3*norm_v*norm_v)),
                        "miss_upper_registered_direction_worst_key": float(ncx2.cdf(tau, 2, lambdas.min())),
                        "miss_upper_uniform_key_average": float(np.mean(ncx2.cdf(tau, 2, lambdas))),
                        "miss_upper_legacy_last_pair": float(ncx2.cdf(tau, 2, pair_lam)),
                    })
                for eps in RELATIVE_MISMATCH_LEVELS:
                    delta_norm = eps * norm_d
                    rho = delta_norm * np.sqrt(1+(norm_d+delta_norm)**2)
                    lower_each = np.asarray([
                        max(0.0, np.sqrt(lam)-item["b"]*rho*norm_v)**2
                        for lam, item in zip(lambdas, allowed_items)])
                    for dataset, tau in thresholds.items():
                        robust_rows.append({
                            "dataset": dataset, "model": name, "sender_one_based": sender+1,
                            "angle_degrees": angle, "relative_D_error": eps,
                            "stacked_error_factor_rho": rho,
                            "uniform_direction_margin": max(0.0, m3-b3*rho),
                            "lambda_registered_direction_worst_key_lower": float(lower_each.min()),
                            "miss_upper_registered_direction_worst_key": float(ncx2.cdf(tau,2,lower_each.min())),
                            "miss_upper_uniform_key_average": float(np.mean(ncx2.cdf(tau,2,lower_each))),
                        })
                    # Deterministic boundary probes supplement the analytic norm-ball bound.
                    perturbations = [np.eye(2), -np.eye(2), ROTATIONS[1], ROTATIONS[3]]
                    perturbations.extend(sign*np.outer(np.eye(2)[a], np.eye(2)[b])
                                         for a in range(2) for b in range(2) for sign in (-1, 1))
                    for item, lam, lower in zip(allowed_items, lambdas, lower_each):
                        for perturbation_direction in perturbations:
                            error = delta_norm*perturbation_direction
                            v1 = (d+error)@v
                            v2_signal = (d+error)@v1
                            perturbed = np.zeros(16)
                            perturbed[10:12] = ROTATIONS[item["codes"][0]]@v
                            perturbed[12:14] = ROTATIONS[item["codes"][1]]@v1
                            perturbed[14:16] = ROTATIONS[item["codes"][2]]@v2_signal
                            actual_lambda = float(np.linalg.norm(item["P"]@frozen_white@perturbed)**2)
                            maximum_checks["mismatch_bound_excess"] = max(
                                maximum_checks["mismatch_bound_excess"], lower-actual_lambda)
                            if eps == 0.0:
                                np.testing.assert_allclose(actual_lambda, lam, atol=2e-9, rtol=2e-12)

        # Exact replay of old split-16 physical and key streams, not new samples.
        for scene in range(6):
            onset = ONSETS[scene % 2]
            angle = ANGLES[scene // 2]
            _, _, physical, _, uniforms, _ = markov.streams(32,16,model_index,scene,0,2)
            keys = markov.quarter_keys(uniforms, True)[0][:, :, model.links[:, 1]]
            reports = physical.y[:, :, model.links[:, 1]].copy()
            reports[:, onset:onset+60] += (
                keys[:, onset:onset+60]@fixtures[angle][None,...,None])[...,0]
            compiled = exp.receiver.matched(reports,keys,ops)
            archive_path = COMP/f"markov_confirm/{name}_attack_{scene}.npz"
            source_files.append(archive_path)
            with np.load(archive_path) as archive:
                archived = archive["quarter_no_repeat_exact_early_link"]
                np.testing.assert_array_equal(
                    (compiled[:,onset:onset+3] > thresholds["W5_split16"]).any(axis=1), archived[:32])
                for edge, (_, sender) in enumerate(model.links):
                    empirical_lookup["W5_split16",name,scene,edge] = (float(archived[:,edge].mean()),len(archived))
            transfer_path = transfer_folder/f"{name}_p2_s{scene}.npz"
            source_files.append(transfer_path)
            with np.load(transfer_path) as archive:
                support_index = next(i for i,x in enumerate(transfer_run["identity"]["supports"])
                                     if x[0]=="all_six")
                arm_index = transfer_run["identity"]["arms"].index("no_repeat_exact")
                early = archive["early"][:,support_index,arm_index]
                for edge in range(6):
                    empirical_lookup["Transfer_split22",name,scene,edge] = (
                        float(early[:,edge].mean()),len(early))
            selected = [row for row in split40_rows if row["arm"]=="A_no_repeat"
                        and row["dynamics"]==name and int(row["scene"])==scene]
            for edge in range(6):
                empirical_lookup["Baldoni_split40",name,scene,edge] = (
                    float(np.mean([json.loads(row["early_link_mask_json"])[edge] for row in selected])),
                    len(selected))
            for report_count in (1,2,3):
                tick = onset+report_count-1
                for path in range(32):
                    for edge,(sender,d,white,_) in enumerate(sender_info):
                        scores = direct_scores(reports[path,tick-7:tick+1,edge],
                                               keys[path,tick-7:tick+1,edge],d,white)
                        error = abs(float(compiled[path,tick,edge])-float(scores.max()))
                        rel = error/max(1.0, abs(float(compiled[path,tick,edge])))
                        maximum_checks["direct_score_absolute_error"] = max(
                            maximum_checks["direct_score_absolute_error"],error)
                        maximum_checks["direct_score_relative_error"] = max(
                            maximum_checks["direct_score_relative_error"],rel)
                        np.testing.assert_allclose(scores.max(),compiled[path,tick,edge],rtol=2e-8,atol=2e-7)
                        if path == 0:
                            audit_rows.append({
                                "model":name,"scene":scene,"onset":onset,"path_id":path,
                                "sender_one_based":sender+1,"report_number":report_count,
                                "timestamp":tick,"true_offset":8-report_count,
                                "direct_true_template_score":scores[8-report_count],
                                "direct_scanned_score":scores.max(),
                                "frozen_scanned_score":compiled[path,tick,edge],
                                "absolute_error":error,
                                "direct_winning_template_offset":int(np.argmax(scores)),
                            })
                        replay_score_count += 1
            changed_reports = reports.copy()
            changed_keys = keys.copy()
            changed_reports[:,onset+3:] += 23.0
            changed_keys[:,onset+3:] = ROTATIONS[2]@changed_keys[:,onset+3:]
            changed = exp.receiver.matched(changed_reports,changed_keys,ops)
            np.testing.assert_array_equal(changed[:,:onset+3],compiled[:,:onset+3])
            future_checks += 1
    assert maximum_checks["mismatch_bound_excess"] < 2e-9
    assert maximum_checks["compressed_pair_energy_excess"] < 2e-9
    assert maximum_checks["fixture_dynamic_error"] < 1e-10
    write_csv("SENDER_MARGINS.csv",margins)
    write_csv("FIRST123_TEMPLATE_MARGINS.csv",first123_rows)
    write_csv("ALL_64_TRIPLE_MATRICES.csv",transition_rows)
    write_csv("PROBABILITY_BY_SENDER_DIRECTION.csv",probability_rows)
    write_csv("PROJECTED_MISMATCH_BOUNDS.csv",robust_rows)
    write_csv("DIRECT_RECEIVER_REPLAY.csv",audit_rows)
    np.savez_compressed(HERE/"FROZEN_GEOMETRY.npz",**geometry_arrays)
    comparison_rows = []
    for dataset in ("W5_split16","Transfer_split22","Baldoni_split40"):
        for model in exp.MODEL:
            for angle in (*ANGLES,"all"):
                scenarios = range(6) if angle=="all" else [
                    scene for scene in range(6) if ANGLES[scene//2]==angle]
                theor = [row for row in probability_rows if row["dataset"]==dataset
                         and row["model"]==model and (angle=="all" or row["angle_degrees"]==angle)]
                observed = [empirical_lookup[dataset,model,scene,edge] for scene in scenarios for edge in range(6)]
                comparison_rows.append({
                    "dataset":dataset,"model":model,"direction":angle,
                    "worst_sender_direction_miss_upper":max(row["miss_upper_registered_direction_worst_key"] for row in theor),
                    "endpoint_equal_weight_miss_upper_worst_keys":float(np.mean([
                        row["miss_upper_registered_direction_worst_key"] for row in theor])),
                    "endpoint_equal_weight_miss_upper_random_keys":float(np.mean([
                        row["miss_upper_uniform_key_average"] for row in theor])),
                    "endpoint_equal_weight_lower_worst_keys":1-float(np.mean([
                        row["miss_upper_registered_direction_worst_key"] for row in theor])),
                    "endpoint_equal_weight_lower_random_keys":1-float(np.mean([
                        row["miss_upper_uniform_key_average"] for row in theor])),
                    "empirical_early_link_rate":float(np.mean([v[0] for v in observed])),
                    "independent_physical_paths":sum(observed[i*6][1] for i in range(len(scenarios))),
                    "threshold":theor[0]["threshold"],
                    "interpretation":"Conditional on frozen threshold; numerical theorem, existing independent empirical dataset",
                })
    write_csv("THEORY_VS_EXISTING_CONFIRMATION.csv",comparison_rows)
    manifest = {
        "status":"PASS_first_three_report_receiver_theory_audit",
        "data_use":"Deterministic enumeration and split-16 replay only. No new physical paths or threshold calibration.",
        "input_commit":subprocess.check_output(["git","rev-parse","HEAD"],cwd=REPO,text=True).strip(),
        "W5_commit":subprocess.check_output(["git","rev-parse","HEAD"],cwd=W5_ROOT,text=True).strip(),
        "W5_frozen_source_checks":source_checks,
        "other_input_sha256":{str(path):sha(path) for path in dict.fromkeys(source_files)},
        "python":platform.python_version(),"numpy":np.__version__,"scipy":scipy.__version__,
        "maximum_errors":maximum_checks,
        "compiled_rank_two_true_suffix_checks":rank_checks,
        "direct_scores_replayed":replay_score_count,
        "replayed_existing_physical_paths":384,
        "future_invariance_cases":future_checks,
        "no_new_independent_samples":True,
        "mismatch_relative_levels":RELATIVE_MISMATCH_LEVELS,
        "script_sha256":sha(Path(__file__)),
    }
    write_json("RUN.json",manifest)
    print(json.dumps(manifest,ensure_ascii=False,indent=2))
    for row in comparison_rows:
        if row["direction"]=="all":
            print(row)


if __name__=="__main__":
    main()
