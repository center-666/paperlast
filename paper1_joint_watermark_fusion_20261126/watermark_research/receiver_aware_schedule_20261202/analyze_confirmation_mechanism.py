"""Post-confirmation mechanism decomposition on the locked W5 paths."""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

import run_confirmation as locked_run

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "confirmation"
PROTOCOL_PATH = HERE / "CONFIRMATION_PROTOCOL.json"
SUMMARY_PATH = RESULTS / "CONFIRMATION_SUMMARY.json"
ARCHIVE_PATH = RESULTS / "CONFIRMATION_PATHS.npz"
CSV_PATH = RESULTS / "MECHANISM_SUMMARY.csv"
REPORT_PATH = RESULTS / "MECHANISM_BRIDGE_ZH.md"
GEOMETRY_PATH = HERE.parent / "half_amplitude_confirm_20261130" / "HALF_AMPLITUDE_GEOMETRY.csv"
GEOMETRY_THRESHOLD = 22.40282852857648
EXPECTED_POWER = {"uniform_phi90": 0.8075265436759648,
                  "schedule_phi90": 0.8378859137325327}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def aggregate(indicator: np.ndarray) -> float:
    return float(indicator.mean())


def paired_interval(difference: np.ndarray, protocol: dict,
                    rng: np.random.Generator) -> tuple[float, list[float]]:
    batch_size = protocol["batch_size"]
    scenes, paths = difference.shape
    if paths % batch_size:
        raise ValueError("Each scene must contain whole resampling batches.")
    batch_means = difference.reshape(scenes, paths // batch_size, batch_size).mean(axis=-1)
    draws = rng.integers(
        batch_means.shape[1],
        size=(protocol["bootstrap_replicates"], scenes, batch_means.shape[1]),
    )
    samples = np.take_along_axis(batch_means[None, ...], draws, axis=2).mean(axis=(1, 2))
    low, high = np.quantile(samples, [0.025, 0.975])
    return float(difference.mean()), [float(low), float(high)]


def detection(scores: np.ndarray, threshold: float) -> np.ndarray:
    return np.any(scores > threshold, axis=2)


def policy_tables(protocol: dict) -> list[np.ndarray]:
    schedules = protocol["schedule_order"]
    successors = (np.arange(4)[:, None] + np.arange(1, 4)[None, :]) % 4
    result = []
    for schedule in schedules:
        table = np.zeros((4, 4))
        table[np.arange(4)[:, None], successors] = protocol[
            "cyclic_successor_probabilities"
        ][schedule]
        np.testing.assert_allclose(table.sum(0), 1, atol=1e-14)
        np.testing.assert_allclose(table.sum(1), 1, atol=1e-14)
        result.append(np.broadcast_to(table, (6, 4, 4)))
    return result


def replay_templates(protocol: dict, archived_scores: np.ndarray, frozen,
                     helper) -> tuple[np.ndarray, np.ndarray, dict]:
    study_root = helper.development.W5_STUDY.parents[1]
    sys.path.insert(0, str(study_root))
    from matched_glrt import build_sender_geometry, sender_template_maps, template_subspace_score

    source, model, generate, _, operators = frozen.exp.old.backend("unstable")
    summary = json.loads(SUMMARY_PATH.read_bytes())
    senders = np.asarray(model.links[:, 1], dtype=int)
    np.testing.assert_array_equal(senders, summary["sender_ids_zero_based"])
    rotations = frozen.exp.ROTATION
    tables = policy_tables(protocol)
    scenes, paths, schedules, _, edges = archived_scores.shape
    true_scores = np.empty((scenes, paths, schedules, edges))
    opposite = np.empty((scenes, paths, schedules, edges), dtype=np.uint8)
    geometries = {
        int(sender): build_sender_geometry(model, int(sender), False, report_count=8)
        for sender in senders
    }
    max_error = 0.0
    mismatch_count = 0
    for scene, (angle, onset) in enumerate(protocol["scene_order"]):
        fixture = source.rotated_raw_attack(model, angle)[0][50:110]
        end = onset + 3
        decision = end - 1
        window_start = decision - 7
        true_offset = onset - window_start
        if true_offset != 5:
            raise AssertionError("The third attacked measurement must use onset offset five.")
        for batch in range(paths // protocol["batch_size"]):
            begin = batch * protocol["batch_size"]
            span = slice(begin, begin + protocol["batch_size"])
            physical, uniforms = helper.draw(generate, model, protocol, "attack", scene, batch)
            raw = physical.y[:, :, senders]
            for schedule, table in enumerate(tables):
                codes = helper.development.sample_codes(uniforms[:, :, senders], table)
                keys = rotations[codes]
                received = raw[:, :end].copy()
                received[:, onset:end] += protocol["fixed_w5_fixture"]["half_amplitude"] * (
                    keys[:, onset:end] @ fixture[None, :3, ..., None]
                )[..., 0]
                replayed = frozen.exp.receiver.matched(
                    received, keys[:, :end], operators
                )[:, onset:end]
                archived = archived_scores[scene, span, schedule]
                errors = np.abs(replayed - archived)
                max_error = max(max_error, float(errors.max()))
                mismatch_count += int(np.count_nonzero(errors > 1e-12))
                three_codes = codes[:, onset:end].astype(np.int16)
                opposite[scene, span, schedule] = (
                    (np.diff(three_codes, axis=1) % 4 == 2).sum(axis=1).astype(np.uint8)
                )
                for edge, sender in enumerate(senders):
                    geometry = geometries[int(sender)]
                    report_window = received[:, window_start:decision + 1, edge]
                    key_window = keys[:, window_start:decision + 1, edge]
                    raw_design = sender_template_maps(
                        model, int(sender), key_window, geometry.attack_state_maps
                    )[:, true_offset]
                    white_report = np.einsum(
                        "rd,bd->br", geometry.whitening_map, report_window.reshape(len(report_window), -1)
                    )
                    white_design = np.einsum(
                        "rd,bdc->brc", geometry.whitening_map, raw_design
                    )
                    true_scores[scene, span, schedule, edge] = template_subspace_score(
                        white_report, white_design
                    )
    if mismatch_count or max_error > 1e-12:
        raise AssertionError(
            f"Replay mismatch: {mismatch_count} scores over tolerance, max={max_error:.3e}"
        )
    if np.any(true_scores > archived_scores[:, :, :, 2] + 1e-8):
        raise AssertionError("True-onset score must not exceed the archived full-scan maximum.")
    return true_scores, opposite, {
        "replayed_physical_paths": scenes * paths,
        "max_abs_scanner_error": max_error,
        "scanner_scores_over_1e-12": mismatch_count,
        "used_new_random_stream": False,
    }


def geometry_powers(protocol: dict) -> tuple[dict[str, float], str]:
    sums = dict.fromkeys(protocol["schedule_order"], 0.0)
    groups = 0
    tuned_p = protocol["cyclic_successor_probabilities"]["schedule_phi90"][1]

    def probability(first: int, second: int, p: float) -> float:
        return p if (second - first) % 4 == 2 else (1.0 - p) / 2.0

    with GEOMETRY_PATH.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            if row["triple"] == "no_repeat_summary":
                continue
            first, second, third = map(int, row["triple"].strip("[]").split(","))
            if first == second or second == third:
                continue
            if not np.isclose(float(row["threshold_no_repeat"]), GEOMETRY_THRESHOLD,
                              rtol=0, atol=1e-12):
                raise ValueError("The frozen geometry threshold differs from the requested value.")
            power = float(row["single_true_template_power_no_repeat"])
            sums["uniform_phi90"] += (
                0.25 * probability(first, second, 1 / 3)
                * probability(second, third, 1 / 3) * power
            )
            sums["schedule_phi90"] += (
                0.25 * probability(first, second, tuned_p)
                * probability(second, third, tuned_p) * power
            )
            groups += 1
    if groups != 18 * 36:
        raise ValueError(f"Expected 648 legal words, read {groups}.")
    result = {name: value / 18 for name, value in sums.items()}
    for name, expected in EXPECTED_POWER.items():
        if abs(result[name] - expected) > 1e-10:
            raise AssertionError(f"Geometry power mismatch for {name}.")
    return result, sha256(GEOMETRY_PATH)


def row(analysis, threshold, schedule, direction, metric, estimate,
        n_paths="", episodes="", low="", high="", note=""):
    return {
        "analysis": analysis, "threshold": threshold, "schedule": schedule,
        "direction": direction, "metric": metric, "n_paths": n_paths,
        "path_link_episodes": episodes, "estimate": f"{estimate:.12g}",
        "ci95_low": "" if low == "" else f"{low:.12g}",
        "ci95_high": "" if high == "" else f"{high:.12g}", "note": note,
    }


def analyze(protocol: dict, summary: dict, archive: dict[str, np.ndarray],
            true_scores: np.ndarray, opposite: np.ndarray, replay: dict):
    schedules = list(protocol["schedule_order"])
    scenes = [tuple(scene) for scene in protocol["scene_order"]]
    raw_scores = archive["early_scores_by_link"]
    holdout = archive["holdout_maxima"]
    scene_count, path_count, schedule_count, _, edge_count = raw_scores.shape
    thresholds = {name: float(summary["thresholds"][name]["threshold"]) for name in schedules}
    for index, schedule in enumerate(schedules):
        diagonal = aggregate(detection(raw_scores[:, :, index], thresholds[schedule]))
        recorded = summary["cumulative_per_link_detection_by_packet"]["all_six"][schedule][2]
        np.testing.assert_allclose(diagonal, recorded, rtol=0.0, atol=1e-14)
    threshold_map = {"tau_U": thresholds[schedules[0]], "tau_W": thresholds[schedules[1]]}
    interval_rng = np.random.default_rng(np.random.SeedSequence(
        [*protocol["rng_namespace"], protocol["rng_purpose_ids"]["bootstrap"]]
    ))
    rows = []
    detection_cache = {}
    primary_contrasts = {}
    direction_groups = {
        "six_scenes_equal": list(range(scene_count)),
        "0deg": [i for i, (angle, _) in enumerate(scenes) if angle == 0],
        "-45deg": [i for i, (angle, _) in enumerate(scenes) if angle == -45],
        "+45deg": [i for i, (angle, _) in enumerate(scenes) if angle == 45],
    }
    for label, threshold in threshold_map.items():
        detection_cache[label] = {}
        for index, schedule in enumerate(schedules):
            hit = detection(raw_scores[:, :, index], threshold)
            detection_cache[label][schedule] = hit
            for direction, selected in direction_groups.items():
                value = aggregate(hit[selected])
                rows.append(row(
                    "cross_threshold_detection", label, schedule, direction,
                    "first_three_full_scan_cumulative", value,
                    len(selected) * path_count, len(selected) * path_count * edge_count,
                    note="Same fixed threshold for either scheduling policy.",
                ))
            health = holdout[:, index] > threshold
            ci = binomtest(int(health.sum()), len(health)).proportion_ci(method="exact")
            if label == ("tau_U" if schedule == schedules[0] else "tau_W"):
                np.testing.assert_allclose(
                    health.mean(), summary["healthy_holdout"][schedule]["fwer"],
                    rtol=0.0, atol=1e-14,
                )
            rows.append(row(
                "cross_threshold_health_fwer", label, schedule, "healthy_validation",
                "whole_path_false_alarm", float(health.mean()), len(health), "",
                float(ci.low), float(ci.high),
                "Apply this threshold to healthy paths generated under this schedule.",
            ))
        left = detection_cache[label][schedules[1]].mean(axis=-1)
        right = detection_cache[label][schedules[0]].mean(axis=-1)
        difference, ci = paired_interval(left - right, protocol, interval_rng)
        primary_contrasts[label] = (difference, ci)
        rows.append(row(
            "cross_threshold_difference", label,
            f"{schedules[1]} minus {schedules[0]}", "six_scenes_equal",
            "first_three_full_scan_cumulative", difference,
            scene_count * path_count, scene_count * path_count * edge_count,
            ci[0], ci[1], "Paired whole-batch bootstrap within each scenario.",
        ))

    decompositions = {}
    component_differences = {}
    for label, threshold in threshold_map.items():
        decompositions[label] = {}
        component_differences[label] = {}
        for index, schedule in enumerate(schedules):
            true = true_scores[:, :, index] > threshold
            third_scan = raw_scores[:, :, index, 2] > threshold
            earlier = np.any(raw_scores[:, :, index, :2] > threshold, axis=2)
            other = third_scan & ~true
            prior_only = earlier & ~third_scan
            cumulative = earlier | third_scan
            np.testing.assert_array_equal(cumulative, true | other | prior_only)
            metrics = {
                "third_true_start_template": true,
                "third_all_candidate_maximum": third_scan,
                "third_other_candidate_only": other,
                "earlier_hit_third_scan_miss": prior_only,
                "first_three_full_scan_cumulative": cumulative,
            }
            decompositions[label][schedule] = metrics
            for name, values in metrics.items():
                rows.append(row(
                    "event_decomposition", label, schedule, "six_scenes_equal", name,
                    aggregate(values), scene_count * path_count,
                    scene_count * path_count * edge_count,
                    note="Disjoint components use a shared threshold.",
                ))
        for name in ("third_true_start_template", "third_other_candidate_only",
                     "earlier_hit_third_scan_miss"):
            left = decompositions[label][schedules[1]][name].mean(axis=-1)
            right = decompositions[label][schedules[0]][name].mean(axis=-1)
            difference, ci = paired_interval(left - right, protocol, interval_rng)
            component_differences[label][name] = (difference, ci)
            rows.append(row(
                "event_component_difference", label,
                f"{schedules[1]} minus {schedules[0]}", "six_scenes_equal", name,
                difference, scene_count * path_count, scene_count * path_count * edge_count,
                ci[0], ci[1], "Contribution to the cumulative detection-rate difference.",
            ))

    geometry, geometry_hash = geometry_powers(protocol)
    old_cut_hits = {}
    for index, schedule in enumerate(schedules):
        old_cut_hits[schedule] = true_scores[:, :, index] > GEOMETRY_THRESHOLD
        for direction, selected in direction_groups.items():
            rows.append(row(
                "old_geometry_threshold_true_template", "22.40282852857648", schedule,
                direction, "third_true_start_template_hit",
                aggregate(old_cut_hits[schedule][selected]), len(selected) * path_count,
                len(selected) * path_count * edge_count,
            ))
        rows.append(row(
            "old_geometry_enumeration", "22.40282852857648", schedule,
            "sender_direction_equal", "single_template_power", geometry[schedule],
            note=f"Frozen geometry table SHA-256 {geometry_hash}.",
        ))

    for direction, selected in (
        ("0deg", direction_groups["0deg"]),
        ("-45deg", direction_groups["-45deg"]),
        ("+45deg", direction_groups["+45deg"]),
    ):
        for index, schedule in enumerate(schedules):
            own_threshold = thresholds[schedule]
            true = true_scores[selected, :, index] > own_threshold
            early = np.any(raw_scores[selected, :, index] > own_threshold, axis=2)
            counts = opposite[selected, :, index]
            for opposite_number in (0, 1, 2):
                mask = counts == opposite_number
                episodes = int(mask.sum())
                paths = int(np.any(mask, axis=-1).sum())
                if episodes == 0:
                    continue
                rows.append(row(
                    "opposite_transition_stratum", "schedule_specific", schedule, direction,
                    f"true_template_hit_opposites_{opposite_number}",
                    float(true[mask].mean()), paths, episodes,
                    note="Descriptive path-link episodes, clustered by physical path.",
                ))
                rows.append(row(
                    "opposite_transition_stratum", "schedule_specific", schedule, direction,
                    f"cumulative_scan_hit_opposites_{opposite_number}",
                    float(early[mask].mean()), paths, episodes,
                    note="Eight-step scanner also uses keys preceding the attack.",
                ))

    report = write_report(
        protocol, schedules, thresholds, threshold_map, detection_cache,
        primary_contrasts, decompositions, component_differences, geometry,
        old_cut_hits, opposite, true_scores, raw_scores, scenes, replay, geometry_hash,
    )
    return rows, report


def write_report(protocol, schedules, thresholds, threshold_map, dcache,
                 primary_contrasts, decompositions, component_differences,
                 geometry, old_hits, opposite, true_scores, scores, scenes,
                 replay, geometry_hash):
    lines = [
        "# 确认后机制分析",
        "",
        "## 首页结论",
        "",
        "固定同一阈值后，配权调度的前三份报文累计全扫描增益仍约为 2.8 个百分点。真实起点模板贡献约 3.1 个百分点；其他候选和早期决策的净增量略为负，部分抵消了该收益。",
        "",
        "| 固定阈值 | 均匀调度早检率 | 配权调度早检率 | 配权减均匀 | 95% 配对区间 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for label in ("tau_U", "tau_W"):
        uniform_rate = aggregate(dcache[label][schedules[0]])
        weighted_rate = aggregate(dcache[label][schedules[1]])
        difference, interval = primary_contrasts[label]
        lines.append(
            f"| {label} = {threshold_map[label]:.6f} | {uniform_rate:.3%} | "
            f"{weighted_rate:.3%} | {100*difference:+.3f} pp | "
            f"[{100*interval[0]:.3f}, {100*interval[1]:.3f}] pp |"
        )
    lines.extend([
        "",
        "真实模板、同一时刻的完整扫描，以及前三份报文累计扫描的事件分解如下。给定同一阈值，真实模板命中、第三份报文仅由其他候选增加的命中，以及前两份命中而第三份扫描漏检的命中互不相交，三者之和等于累计早检率。",
        "",
        "| 阈值 | 调度 | 第三份真实模板 | 第三份全扫描 | 其他候选独有增量 | 前三份累计早检 | 前两份命中、第三份漏检 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for label in ("tau_U", "tau_W"):
        for schedule in schedules:
            metrics = decompositions[label][schedule]
            values = [aggregate(metrics[name]) for name in (
                "third_true_start_template", "third_all_candidate_maximum",
                "third_other_candidate_only", "first_three_full_scan_cumulative",
                "earlier_hit_third_scan_miss",
            )]
            lines.append(f"| {label} | {schedule} | " +
                         " | ".join(f"{value:.3%}" for value in values) + " |")
    lines.extend([
        "",
        "| 固定阈值 | 增益分量 | 配权减均匀 | 95% 配对区间 |",
        "| --- | --- | ---: | ---: |",
    ])
    labels = {
        "third_true_start_template": "第三份真实起点模板",
        "third_other_candidate_only": "第三份其他候选独有命中",
        "earlier_hit_third_scan_miss": "前两份命中、第三份扫描漏检",
    }
    for label in ("tau_U", "tau_W"):
        for metric, display in labels.items():
            difference, interval = component_differences[label][metric]
            lines.append(
                f"| {label} | {display} | {100*difference:+.3f} pp | "
                f"[{100*interval[0]:.3f}, {100*interval[1]:.3f}] pp |"
            )
    lines.extend([
        "",
        "## 交叉阈值下的健康误报",
        "",
        "| 分数调度 | 应用阈值 | 健康留出误报路径 | 整路径 FWER | 95% 精确区间 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    with np.load(ARCHIVE_PATH, allow_pickle=False) as saved:
        holdout = saved["holdout_maxima"]
    for label, threshold in threshold_map.items():
        for index, schedule in enumerate(schedules):
            flags = holdout[:, index] > threshold
            ci = binomtest(int(flags.sum()), len(flags)).proportion_ci(method="exact")
            lines.append(
                f"| {schedule} | {threshold:.6f} | {int(flags.sum()):,}/{len(flags):,} | "
                f"{flags.mean():.3%} | [{ci.low:.3%}, {ci.high:.3%}] |"
            )
    lines.extend([
        "",
        "## 旧几何阈值上的真实模板核对",
        "",
        f"在旧几何表冻结阈值 {GEOMETRY_THRESHOLD:.14f} 上，本批重放的第三份真实起点模板命中率与冻结几何枚举值如下。",
        "",
        "| 调度 | 重放实测模板命中率 | 高斯单模板几何枚举功效 |",
        "| --- | ---: | ---: |",
    ])
    for index, schedule in enumerate(schedules):
        lines.append(f"| {schedule} | {aggregate(old_hits[schedule]):.3%} | {geometry[schedule]:.3%} |")
    lines.extend([
        "",
        "几何枚举对六个发送端和三个方向等权，并按各调度的三态密钥词概率加权。实测列来自确认路径的真实模板分数，采用同一个旧阈值。单模板高斯功效与路径实测越阈率属于不同统计量。",
        "",
        "## 受扰窗内相反转移分层",
        "",
        "三份受扰测量之间只有两次密钥转移。命中按各调度本身的确认阈值计算。全扫描分层仅作描述，因为八拍扫描窗也使用攻击开始前的密钥历史。样本量按路径–链路对列示，不把同一路径的六条边视为独立物理路径。",
        "",
        "| 方向 | 调度 | 相反转移数 | 路径–链路对 | 第三份真实模板命中 | 前三份全扫描命中 |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ])
    directions = {
        "0deg": [i for i, (angle, _) in enumerate(scenes) if angle == 0],
        "-45deg": [i for i, (angle, _) in enumerate(scenes) if angle == -45],
        "+45deg": [i for i, (angle, _) in enumerate(scenes) if angle == 45],
    }
    for direction, selected in directions.items():
        for index, schedule in enumerate(schedules):
            threshold = thresholds[schedule]
            template_hit = true_scores[selected, :, index] > threshold
            scan_hit = np.any(scores[selected, :, index] > threshold, axis=2)
            counts = opposite[selected, :, index]
            for number in (0, 1, 2):
                mask = counts == number
                sample_count = int(mask.sum())
                if sample_count:
                    lines.append(
                        f"| {direction} | {schedule} | {number} | {sample_count:,} | "
                        f"{template_hit[mask].mean():.3%} | {scan_hit[mask].mean():.3%} |"
                    )
    zero_share = {schedule: float(np.mean(opposite[:, :, i] == 0))
                  for i, schedule in enumerate(schedules)}
    p = protocol["cyclic_successor_probabilities"][schedules[1]][1]
    lines.extend([
        "",
        f"零相反转移比例为均匀调度 {zero_share[schedules[0]]:.3%}、配权调度 {zero_share[schedules[1]]:.3%}；理论值分别为 {(1-1/3)**2:.3%} 和 {(1-p)**2:.3%}。",
        "",
        "## 输入与重放",
        "",
        "- 分析身份：确认后的机制分析。没有重新选参，也没有增加独立样本。",
        f"- 确认协议 SHA-256：{sha256(PROTOCOL_PATH)}。",
        f"- 确认逐路径归档 SHA-256：{sha256(ARCHIVE_PATH)}。",
        f"- W5 冻结提交：{protocol['frozen_w5_sha']}。",
        f"- 研究基线提交：{protocol['research_base_sha']}。",
        f"- Replayed original path IDs 0-1023 within each scene; seed root {protocol['rng_namespace']}, attack purpose {protocol['rng_purpose_ids']['attack']}; no new paths.",
        f"- Mechanism analysis script SHA-256: {sha256(Path(__file__))}.",
        f"- 冻结几何表 SHA-256：{geometry_hash}。",
        f"- 确认运行脚本 SHA-256：{protocol['source_hashes']['runner']['sha256']}。冻结模型、扫描器与配置哈希列在确认协议的 source_hashes 中。",
        f"- 按协议原有随机流确定性重放 {replay['replayed_physical_paths']:,} 条路径与密钥，没有生成新样本。",
        f"- 重放扫描分数与归档最大绝对差 {replay['max_abs_scanner_error']:.3e}；超过 1e-12 的不一致数为 {replay['scanner_scores_over_1e-12']}。",
        "- 原归档保存前三个决策时刻的全扫描最大分数，没有候选模板分数。真实起点模板分数由锁定随机流重放恢复，并先与归档扫描分数逐项核验。",
        "",
        "配对区间按六场景分层，整批重抽 32 条路径，先在每条路径内平均六条链路，条件于已校准阈值。",
        "",
    ])
    return "\n".join(lines)

def main():
    protocol = json.loads(PROTOCOL_PATH.read_bytes())
    summary = json.loads(SUMMARY_PATH.read_bytes())
    if sha256(PROTOCOL_PATH) != summary["protocol_sha256"]:
        raise ValueError("Confirmation protocol hash mismatch.")
    if sha256(ARCHIVE_PATH) != summary["path_archive_sha256"]:
        raise ValueError("Confirmation archive hash mismatch.")
    locked_protocol, frozen = locked_run.locked_inputs()
    if locked_protocol != protocol:
        raise ValueError("Locked source or configuration differs from the protocol.")
    with np.load(ARCHIVE_PATH, allow_pickle=False) as saved:
        archive = {key: saved[key] for key in saved.files}
    raw_scores = archive["early_scores_by_link"]
    true_scores, opposite, replay = replay_templates(protocol, raw_scores, frozen, locked_run)
    rows, report = analyze(protocol, summary, archive, true_scores, opposite, replay)
    with CSV_PATH.open("w", newline="", encoding="utf-8-sig") as stream:
        fields = ["analysis", "threshold", "schedule", "direction", "metric",
                  "n_paths", "path_link_episodes", "estimate", "ci95_low", "ci95_high", "note"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    REPORT_PATH.write_text(report, encoding="utf-8", newline="\n")
    print(f"Wrote {REPORT_PATH}")
    print(f"Wrote {CSV_PATH}")
    print(f"Replay max scanner error: {replay['max_abs_scanner_error']:.3e}")


if __name__ == "__main__":
    main()

