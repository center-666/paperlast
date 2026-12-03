"""Verify the locked W5 confirmation archive and generate its Chinese report."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess

import numpy as np
from scipy.stats import beta

HERE = Path(__file__).resolve().parent
PROTOCOL = HERE / "CONFIRMATION_PROTOCOL.json"
RESULTS = HERE / "confirmation"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_provenance(protocol, summary, archive, frozen_root):
    np.testing.assert_equal(sha256(PROTOCOL), summary["protocol_sha256"])
    np.testing.assert_equal(sha256(archive), summary["path_archive_sha256"])

    frozen_commit = subprocess.check_output(
        ["git", "-C", str(frozen_root), "rev-parse", "HEAD"], text=True
    ).strip()
    np.testing.assert_equal(frozen_commit, protocol["frozen_w5_sha"])
    roots = {"research": HERE, "frozen_w5": frozen_root}
    for name, record in protocol["source_hashes"].items():
        path = roots[record["root"]] / record["path"]
        np.testing.assert_equal(sha256(path), record["sha256"], err_msg=name)

    namespace = protocol["rng_namespace"]
    if namespace in protocol["development_rng_namespaces_excluded"]:
        raise ValueError("The confirmation shares a development RNG namespace.")
    purposes = protocol["rng_purpose_ids"]
    if set(purposes) != {"calibration", "holdout", "attack", "bootstrap"}:
        raise ValueError("Expected four named RNG streams.")
    np.testing.assert_equal(len(set(purposes.values())), len(purposes))


def verify_health(protocol, summary, calibration, holdout):
    names = protocol["schedule_order"]
    n_calibration = protocol["calibration_paths"]
    n_holdout = protocol["holdout_paths"]
    target = protocol["healthy_fwer_target"]
    np.testing.assert_equal(calibration.shape, (n_calibration, len(names)))
    np.testing.assert_equal(holdout.shape, (n_holdout, len(names)))

    rank = math.ceil((n_calibration + 1) * (1 - target))
    cutoffs = np.sort(calibration, axis=0)[rank - 1]
    health = {}
    for index, name in enumerate(names):
        threshold = summary["thresholds"][name]
        np.testing.assert_equal(threshold, {
            "threshold": float(cutoffs[index]),
            "one_based_rank": rank,
            "paths": n_calibration,
            "target_fwer": target,
            "alarm": "score > threshold",
        })

        hits = int((holdout[:, index] > cutoffs[index]).sum())
        ci = [
            beta.ppf(0.025, hits, n_holdout - hits + 1) if hits else 0.0,
            beta.ppf(0.975, hits + 1, n_holdout - hits) if hits < n_holdout else 1.0,
        ]
        fwer = hits / n_holdout
        recorded = summary["healthy_holdout"][name]
        np.testing.assert_equal([hits, n_holdout, fwer],
                                [recorded["hits"], recorded["paths"], recorded["fwer"]])
        np.testing.assert_allclose(ci, recorded["ci95"], rtol=0, atol=1e-12)
        health[name] = {"hits": hits, "fwer": fwer, "ci95": ci}

    low, high = protocol["healthy_fwer_bounds"]
    rates = [entry["fwer"] for entry in health.values()]
    aligned = (
        all(low <= rate <= high for rate in rates)
        and abs(rates[1] - rates[0]) <= protocol["healthy_fwer_max_abs_difference"]
    )
    np.testing.assert_equal(aligned, summary["healthy_alignment_pass"])
    return cutoffs, health, aligned


def verify_detection(protocol, summary, cutoffs, scores, archived_flags):
    names = protocol["schedule_order"]
    scenes = protocol["scene_order"]
    paths = protocol["paths_per_scene"]
    links = protocol["fixed_w5_fixture"]["edges"]
    n_scenes = len(scenes)
    score_shape = (n_scenes, paths, len(names), 3, links)
    np.testing.assert_equal(scores.shape, score_shape)
    np.testing.assert_equal(archived_flags.shape, score_shape)
    np.testing.assert_equal(archived_flags.dtype, np.dtype(bool))
    np.testing.assert_equal(n_scenes * paths, summary["confirmation_paths"])

    exceeds = scores > cutoffs[None, None, :, None, None]
    flags = exceeds.cumsum(axis=3) > 0
    np.testing.assert_array_equal(flags, archived_flags)

    groups = {"all_six": list(range(n_scenes))}
    for index, (angle, onset) in enumerate(scenes):
        groups.setdefault(f"{angle:g}deg", []).append(index)
        groups[f"{angle:g}deg_onset{onset}"] = [index]
    reported = summary["cumulative_per_link_detection_by_packet"]
    np.testing.assert_equal(set(groups), set(reported))

    rates = {}
    for group, indices in groups.items():
        rates[group] = flags[indices].mean(axis=(0, 1, 4))
        np.testing.assert_allclose(
            rates[group], [reported[group][name] for name in names], rtol=0, atol=1e-12
        )
    return flags, rates


def verify_paired_inference(protocol, summary, flags):
    n_scenes = len(protocol["scene_order"])
    batch_size = protocol["batch_size"]
    n_paths = protocol["paths_per_scene"]
    n_batches, leftover = divmod(n_paths, batch_size)
    np.testing.assert_equal(leftover, 0)

    # Reduce monitored links within a physical path before resampling whole batches.
    path_rates = flags[:, :, :, -1, :].mean(axis=-1)
    linked_differences = path_rates[:, :, 1] - path_rates[:, :, 0]
    by_batch = linked_differences.reshape(n_scenes, n_batches, batch_size).mean(axis=2)
    seed = [*protocol["rng_namespace"], protocol["rng_purpose_ids"]["bootstrap"]]
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    indices = rng.integers(n_batches, size=(protocol["bootstrap_replicates"], n_scenes, n_batches))
    bootstrapped = np.take_along_axis(by_batch[None, :, :], indices, axis=2).mean(axis=(1, 2))
    difference = float(linked_differences.mean())
    interval = np.quantile(bootstrapped, [0.025, 0.975])
    recorded = summary["paired_primary"]
    np.testing.assert_allclose(
        [difference, *interval], [recorded["difference"], *recorded["ci95"]], rtol=0, atol=1e-14
    )
    return difference, interval


def verify_transitions(protocol, counts):
    names = protocol["schedule_order"]
    states = len(protocol["codebook_degrees"])
    fixture = protocol["fixed_w5_fixture"]
    last_step = fixture["scoring_steps_zero_based_inclusive"][-1]
    path_count = len(protocol["scene_order"]) * protocol["paths_per_scene"]
    expected_total = last_step * fixture["edges"] * path_count
    np.testing.assert_equal(counts.shape, (len(names), states, states))
    np.testing.assert_equal(np.issubdtype(counts.dtype, np.integer), True)
    np.testing.assert_equal(counts.sum(axis=(1, 2)), expected_total)

    offsets = (np.arange(states)[None, :] - np.arange(states)[:, None]) % states
    observed_opposite = {}
    for name, transition_counts in zip(names, counts):
        probabilities = np.asarray(protocol["cyclic_successor_probabilities"][name])
        np.testing.assert_equal(probabilities.shape, (states - 1,))
        np.testing.assert_allclose(probabilities.sum(), 1.0, rtol=0, atol=1e-14)
        by_offset = np.bincount(offsets.ravel(), weights=transition_counts.ravel(), minlength=states)
        np.testing.assert_array_equal(
            transition_counts > 0, np.r_[False, probabilities > 0][offsets]
        )
        supported = probabilities[probabilities > 0]
        entropy = -np.sum(supported * np.log2(supported))
        np.testing.assert_allclose(entropy, protocol["entropy_bits_per_step"][name], rtol=0, atol=1e-14)
        observed_opposite[name] = by_offset[states // 2] / expected_total
    return observed_opposite


def write_report(path, protocol, summary, cutoffs, health, rates, difference, interval, aligned,
                 passed, observed_opposite):
    uniform, tuned = protocol["schedule_order"]
    n_attack = summary["confirmation_paths"]
    n_cal = protocol["calibration_paths"]
    n_holdout = protocol["holdout_paths"]
    batch = protocol["batch_size"]
    replicates = protocol["bootstrap_replicates"]
    scenes = protocol["scene_order"]
    angles = dict.fromkeys(angle for angle, _ in scenes)
    entropy = protocol["entropy_bits_per_step"]
    p = protocol["cyclic_successor_probabilities"][tuned][1]
    low_fwer, high_fwer = protocol["healthy_fwer_bounds"]
    max_gap = protocol["healthy_fwer_max_abs_difference"]

    lines = [
        "# W5 半幅值独立配对确认",
        "",
        f"在原 90° 四态正交码本上，均匀禁重复调度的相反转移概率为 1/3，"
        f"配权调度为 {p:.11f}。两者熵率分别为 {entropy[uniform]:.5f} 和 "
        f"{entropy[tuned]:.5f} bit/步。本轮用 {n_attack:,} 条独立于开发集的配对路径，"
        f"六个场景各 {protocol['paths_per_scene']:,} 条。",
        "",
        "## 健康路径误报",
        "",
        f"各调度分别用 {n_cal:,} 条健康路径的整路径最大评分校准阈值，并用另 "
        f"{n_holdout:,} 条健康路径估计整路径误报率。仅在评分严格超过阈值时报警。",
        "",
        "| 调度 | 阈值 | 误报路径数 | 健康 FWER | 95% 精确区间 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for index, (name, label) in enumerate(zip((uniform, tuned), ("均匀禁重复", "配权禁重复"))):
        data = health[name]
        low, high = data["ci95"]
        lines.append(
            f"| {label} | {cutoffs[index]:.3f} | {data['hits']}/{n_holdout:,} | "
            f"{data['fwer']:.3%} | [{low:.3%}, {high:.3%}] |"
        )
    gap = abs(health[tuned]["fwer"] - health[uniform]["fwer"])
    lines.extend([
        "",
        f"误报率相差 {100 * gap:.3f} 个百分点。两组各处于 {low_fwer:.0%}–{high_fwer:.0%}"
        f"且相差至多 {100 * max_gap:g} 个百分点的判据{'通过' if aligned else '未通过'}。",
        "",
        "## 逐步累计检出",
        "",
        "| 方向 | 调度 | 首份报文 | 前两份 | 前三份 |",
        "| --- | --- | ---: | ---: | ---: |",
    ])
    groups = [("all_six", "六场景等权"), *((f"{angle:g}deg", f"{angle:+g}°" if angle else "0°")
                                      for angle in angles)]
    for group, direction in groups:
        for values, label in zip(rates[group], ("均匀禁重复", "配权禁重复")):
            lines.append(f"| {direction} | {label} | " + " | ".join(f"{v:.3%}" for v in values) + " |")

    lines.extend([
        "",
        f"主比较的前三份报文累计逐边检出率差为 **{100 * difference:+.3f} 个百分点**，"
        f"95% 配对区间为 **[{100 * interval[0]:.3f}, {100 * interval[1]:.3f}]**。"
        f"区间由场景内配对重抽整批路径得到，每批 {batch} 条，共 {replicates:,} 次，"
        f"条件于已校准阈值。预定的确认判据{'通过' if passed else '未通过'}。"
        "方向分解为描述性结果。",
        "",
        "## 复核范围",
        "",
        "独立复算使用归档评分和整路径最大值，覆盖阈值秩、严格越阈、累计报警、"
        "健康 FWER、配对区间及两项确认判据。协议、归档及协议中列出的来源文件 SHA-256 均一致。"
        f"受扰场景归档中，两组相反转移频率分别为 {observed_opposite[uniform]:.3%} "
        f"和 {observed_opposite[tuned]:.3%}。",
        "",
        "结论适用于原 90° 码本下的 W5 半幅值确认。更改码本角度的结果来自独立的开发筛查。"
        "本报告复算归档统计量，物理仿真及原始评分由锁定的运行脚本生成。",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen-root", type=Path,
                        default=Path(os.environ.get("W5_ROOT", r"D:\paperlast-w5-frozen-b5d2bb9")))
    parser.add_argument("--report", type=Path, default=RESULTS / "CONFIRMATION_RESULTS_ZH.md")
    args = parser.parse_args()

    protocol = json.loads(PROTOCOL.read_bytes())
    summary = json.loads((RESULTS / "CONFIRMATION_SUMMARY.json").read_bytes())
    archive = RESULTS / "CONFIRMATION_PATHS.npz"
    verify_provenance(protocol, summary, archive, args.frozen_root)
    np.testing.assert_equal(protocol["schedule_order"], ["uniform_phi90", "schedule_phi90"])
    np.testing.assert_equal(protocol["codebook_degrees"], [0, 90, 180, 270])

    with np.load(archive, allow_pickle=False) as records:
        calibration = records["calibration_maxima"]
        holdout = records["holdout_maxima"]
        scores = records["early_scores_by_link"]
        archived_flags = records["early_alarm_by_link"]
        transition_counts = records["transition_counts"]
    if any(not np.isfinite(values).all() for values in (calibration, holdout, scores)):
        raise ValueError("Nonfinite scores in the confirmation archive.")

    cutoffs, health, aligned = verify_health(protocol, summary, calibration, holdout)
    flags, rates = verify_detection(protocol, summary, cutoffs, scores, archived_flags)
    difference, interval = verify_paired_inference(protocol, summary, flags)
    observed_opposite = verify_transitions(protocol, transition_counts)
    passed = aligned and interval[0] > 0
    np.testing.assert_equal(passed, summary["confirmation_pass"])

    write_report(args.report, protocol, summary, cutoffs, health, rates, difference, interval,
                 aligned, passed, observed_opposite)
    print(f"Verified {summary['confirmation_paths']:,} paired paths and the protocol decision.")
    print(f"Primary contrast: {100 * difference:+.3f} pp "
          f"(95% CI {100 * interval[0]:.3f} to {100 * interval[1]:.3f} pp).")
    print(f"Wrote {args.report}")


if __name__ == "__main__":
    main()