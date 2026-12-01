"""Generate manuscript results displays from split42 paths and a pinned Baldoni report."""

from __future__ import annotations

import csv
import hashlib
import json
import re
import subprocess
from bisect import bisect_left
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


PROJECT = Path(__file__).resolve().parents[1]
REPOSITORY = PROJECT.parent
CONFIRM = (
    REPOSITORY
    / "paper1_joint_watermark_fusion_20261126"
    / "watermark_research"
    / "half_amplitude_confirm_20261130"
    / "confirm_split42"
)
LOCK = (
    REPOSITORY
    / "paper1_joint_watermark_fusion_20261126"
    / "watermark_research"
    / "half_amplitude_confirm_20261130"
    / "HALF_AMPLITUDE_LOCK_SPLIT42.json"
)
BALDONI_SOURCE_COMMIT = "5004167343d7da884d2bb60363cd35bb7819d0d6"
BALDONI_SOURCE_PATH = (
    "paper1_joint_watermark_fusion_20261126/watermark_research/"
    "BALDONI_W5_CONFIRM_RESULTS_V10_ZH.md"
)
BALDONI_SOURCE_SHA256 = "c3fd07c22e1027ad94dbd0e37c629767623891945ea03063cd121481944e7801"

ARMS = ("no_repeat", "iid", "no_opposite")
ARM_LABELS = {
    "no_repeat": "No-repeat",
    "iid": "IID",
    "no_opposite": "No-opposite",
}
ARM_COLORS = {"no_repeat": "#146C94", "iid": "#D97706", "no_opposite": "#6B7280"}
LATEX_ROW_END = r" \\"


def read_csv(filename: str) -> list[dict[str, str]]:
    with (CONFIRM / filename).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write an empty table: {path}")
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def edge_rate(mask_text: str) -> float:
    mask = json.loads(mask_text)
    if not mask:
        raise ValueError("A path endpoint requires at least one monitored edge")
    return sum(mask) / len(mask)


def write_primary_table(
    scenes: list[dict[str, str]],
    comparisons: list[dict[str, str]],
    scene_count: int,
) -> Path:
    arm_rates = {
        arm: sum(float(row["early_link_rate"]) for row in scenes if row["arm"] == arm) / scene_count
        for arm in ARMS
    }
    primary = next(row for row in comparisons if row["comparison"] == "A_minus_B")
    paths_per_scene = int(scenes[0]["paths"])
    output = PROJECT / "tables" / "primary_results.tex"
    lines = [
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{lrr}",
        r"\toprule",
        r"Method & Detection rate (\%) & Attack paths \\",
        r"\midrule",
    ]
    for arm in ARMS:
        path_count = f"{paths_per_scene * scene_count:,}".replace(",", r"\,")
        row = f"{ARM_LABELS[arm]} & {100 * arm_rates[arm]:.3f} & {path_count}"
        lines.append(row + LATEX_ROW_END)
    lines.extend([
        r"\addlinespace",
        r"\multicolumn{3}{l}{A--B difference: "
        f"{100 * float(primary['difference_left_minus_right']):+.3f} pp "
        "(95\\% CI: "
        f"{100 * float(primary['lower95_pointwise']):+.3f}, "
        f"{100 * float(primary['upper95_pointwise']):+.3f})" + "}" + LATEX_ROW_END,
        r"\bottomrule",
        r"\end{tabular}%",
        "}",
        "",
    ])
    output.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return output


def write_health_table(rows: list[dict[str, str]]) -> Path:
    selected = [row for row in rows if row["arm"] in ARMS]
    output = PROJECT / "tables" / "health_fwer.tex"
    lines = [
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Model / method & Threshold & False-alarm paths & FWER (\%) & 95\% exact CI (\%) \\",
        r"\midrule",
    ]
    for row in selected:
        lower, upper = json.loads(row["CI95"])
        body = (
            f"{row['model'].capitalize()} / {ARM_LABELS[row['arm']]} & "
            f"{float(row['threshold']):.6f} & "
            f"{row['hits']}/{row['paths']} & "
            f"{100 * float(row['FWER']):.3f} & "
            f"[{100 * lower:.3f}, {100 * upper:.3f}]"
        )
        lines.append(body + LATEX_ROW_END)
    lines.extend([r"\bottomrule", r"\end{tabular}%", "}", ""])
    output.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    return output


def build_direction_data(
    path_rows: list[dict[str, str]],
    directions: tuple[float, ...],
) -> list[dict[str, object]]:
    grouped: dict[tuple[float, str], list[list[float]]] = {
        (direction, arm): [[], [], []]
        for direction in directions
        for arm in ARMS
    }
    for row in path_rows:
        direction = float(row["angle"])
        arm = row["arm"]
        key = (direction, arm)
        if key not in grouped:
            raise ValueError(f"Unexpected direction/arm in split42 path table: {key}")
        grouped[key][0].append(edge_rate(row["cumulative_report1_edge_mask_json"]))
        grouped[key][1].append(edge_rate(row["cumulative_report2_edge_mask_json"]))
        grouped[key][2].append(float(row["early_link_rate"]))

    output_rows: list[dict[str, object]] = []
    for direction in directions:
        for arm in ARMS:
            values = grouped[(direction, arm)]
            output_rows.append({
                "direction_degrees": direction,
                "arm": arm,
                "report_1_cumulative_rate": sum(values[0]) / len(values[0]),
                "reports_1_2_cumulative_rate": sum(values[1]) / len(values[1]),
                "reports_1_3_cumulative_rate": sum(values[2]) / len(values[2]),
                "paths": len(values[0]),
            })
    return output_rows


def write_direction_table(
    data_rows: list[dict[str, object]],
    directions: tuple[float, ...],
) -> tuple[Path, Path]:
    output = PROJECT / "tables" / "directional_detection.tex"
    lines = [
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Direction & Method & Report 1 (\%) & Reports 1--2 (\%) & Reports 1--3 (\%) \\",
        r"\midrule",
    ]
    for direction in directions:
        for row in data_rows:
            if row["direction_degrees"] != direction:
                continue
            arm = str(row["arm"])
            body = (
                f"{direction:g} & {ARM_LABELS[arm]} & "
                f"{100 * float(row['report_1_cumulative_rate']):.3f} & "
                f"{100 * float(row['reports_1_2_cumulative_rate']):.3f} & "
                f"{100 * float(row['reports_1_3_cumulative_rate']):.3f}"
            )
            lines.append(body + LATEX_ROW_END)
        if direction != directions[-1]:
            lines.append(r"\addlinespace")
    lines.extend([r"\bottomrule", r"\end{tabular}%", "}", ""])
    output.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    data_csv = PROJECT / "tables" / "directional_detection_data.csv"
    write_csv(data_csv, data_rows)
    return output, data_csv


def write_estimation_table(
    mse_rows: list[dict[str, str]],
    event_rows: list[dict[str, str]],
) -> Path:
    mse_by_arm = {row["arm"]: row for row in mse_rows}
    paired_paths = int(mse_by_arm["no_repeat"]["paths"])
    output = PROJECT / "tables" / "estimation_and_tail.tex"
    lines = [
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        r"Method & Mean & Median & P99 & Maximum & Recovery mean \\",
        r"\midrule",
    ]
    for arm in ARMS:
        row = mse_by_arm[arm]
        body = (
            f"{ARM_LABELS[arm]} & {float(row['attack_mean']):.5f} & "
            f"{float(row['attack_median']):.5f} & {float(row['attack_p99']):.5f} & "
            f"{float(row['attack_max']):.5f} & {float(row['recovery_mean']):.5f}"
        )
        lines.append(body + LATEX_ROW_END)
    lines.extend([
        r"\bottomrule", r"\end{tabular}%", "}", "",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{lrrr}", r"\toprule",
        r"Event & A-only paths & B-only paths & Paired paths \\", r"\midrule",
    ])
    for event, label in (
        ("late", "Post-alarm large acceptance"),
        ("registered_tail", "Large-loss event"),
    ):
        row = next(item for item in event_rows
                   if item["comparison"] == "A_minus_B" and item["event"] == event)
        lines.append(
            f"{label} & {row['left_only']} & {row['right_only']} & {paired_paths}"
            + LATEX_ROW_END
        )
    lines.extend([r"\bottomrule", r"\end{tabular}%", "}", ""])
    output.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    return output


def write_direction_figure(
    data_rows: list[dict[str, object]],
    directions: tuple[float, ...],
) -> list[Path]:
    reports = (1, 2, 3)
    figure, axes = plt.subplots(1, len(directions), figsize=(10.2, 3.3), sharey=True)
    if len(directions) == 1:
        axes = [axes]
    legend_handles = None
    legend_labels = None
    for axis, direction in zip(axes, directions):
        for arm in ARMS:
            row = next(item for item in data_rows
                       if item["direction_degrees"] == direction and item["arm"] == arm)
            rates = [
                float(row["report_1_cumulative_rate"]),
                float(row["reports_1_2_cumulative_rate"]),
                float(row["reports_1_3_cumulative_rate"]),
            ]
            styles = {
                "no_repeat": ("-", "o", 2.1, 5.0),
                "iid": ("-", "s", 1.8, 4.5),
                "no_opposite": ("--", "^", 1.8, 5.0),
            }
            line_style, marker, line_width, marker_size = styles[arm]
            axis.plot(
                reports,
                [100 * value for value in rates],
                linestyle=line_style,
                marker=marker,
                linewidth=line_width,
                markersize=marker_size,
                color=ARM_COLORS[arm],
                label=ARM_LABELS[arm],
                zorder=3 if arm == "no_repeat" else 2,
            )
        if legend_handles is None:
            legend_handles, legend_labels = axis.get_legend_handles_labels()
        axis.set_title(f"{direction:g}$^\\circ$")
        axis.set_xticks(reports)
        axis.set_xlabel("Attacked reports observed")
        axis.set_ylim(0, 103)
        axis.grid(True, axis="y", alpha=0.25, linewidth=0.7)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        if direction == -45.0:
            axis.annotate(
                "All three: 100%",
                xy=(1.85, 100),
                xytext=(1.3, 87),
                ha="center",
                arrowprops={"arrowstyle": "-", "color": "#4B5563", "lw": 0.8},
                fontsize=8,
                color="#374151",
            )
    axes[0].set_ylabel("Cumulative edge detection (%)")
    figure.legend(legend_handles, legend_labels, loc="upper center", ncol=3,
                  frameon=False, bbox_to_anchor=(0.5, 1.03))
    figure.subplots_adjust(left=0.09, right=0.99, bottom=0.20, top=0.82, wspace=0.10)
    pdf = PROJECT / "figures" / "cumulative_detection_by_direction.pdf"
    png = PROJECT / "figures" / "cumulative_detection_by_direction.png"
    metadata = {
        "Title": "Cumulative early detection by attack direction",
        "Creator": "paper1_manuscript/scripts/generate_results.py",
        "CreationDate": None,
        "ModDate": None,
    }
    figure.savefig(pdf, metadata=metadata)
    figure.savefig(png, dpi=300)
    plt.close(figure)
    return [pdf, png]


def write_attack_mse_ccdf(
    path_rows: list[dict[str, str]],
    mse_summary_rows: list[dict[str, str]],
) -> list[Path]:
    mse_by_arm: dict[str, list[float]] = {arm: [] for arm in ARMS}
    for row in path_rows:
        arm = row["arm"]
        if arm not in mse_by_arm:
            raise ValueError(f"Unexpected arm in split42 path table: {arm}")
        value = float(row["attack_five_mse"])
        if not (value > 0.0):
            raise ValueError("The empirical MSE CCDF requires positive finite values")
        mse_by_arm[arm].append(value)

    expected_paths = 25_344
    for arm, values in mse_by_arm.items():
        if len(values) != expected_paths:
            raise ValueError(f"Unexpected split42 path count for {arm}: {len(values)}")
    summary_by_arm = {row["arm"]: row for row in mse_summary_rows}
    for arm, values in mse_by_arm.items():
        source_maximum = float(summary_by_arm[arm]["attack_max"])
        if abs(max(values) - source_maximum) > 1e-12:
            raise ValueError(f"Pathwise and summary MSE maxima disagree for {arm}")

    figure, axis = plt.subplots(figsize=(7.1, 4.3))
    styles = {
        "no_repeat": ("-", "#146C94", 2.2),
        "iid": ("-", "#D97706", 1.9),
        "no_opposite": ("--", "#6B7280", 1.9),
    }
    ccdf_rows: list[dict[str, object]] = []
    for arm in ARMS:
        values = sorted(mse_by_arm[arm])
        distinct_values = sorted(set(values))
        survival = [
            (len(values) - bisect_left(values, value)) / len(values)
            for value in distinct_values
        ]
        line_style, color, line_width = styles[arm]
        axis.step(
            distinct_values,
            survival,
            where="pre",
            linestyle=line_style,
            linewidth=line_width,
            color=color,
            label=f"{ARM_LABELS[arm]} (observed max {values[-1]:.4g})",
        )
        ccdf_rows.extend({
            "arm": arm,
            "attack_five_mse_threshold": value,
            "empirical_ccdf_ge": probability,
            "paths": len(values),
        } for value, probability in zip(distinct_values, survival))

    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set_xlabel("Five-node attack-window MSE threshold")
    axis.set_ylabel("Empirical fraction of paths at or above threshold")
    axis.grid(True, which="major", alpha=0.25, linewidth=0.7)
    axis.grid(True, which="minor", alpha=0.12, linewidth=0.45)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.legend(frameon=False, loc="upper right", fontsize=8)
    figure.tight_layout()

    pdf = PROJECT / "figures" / "attack_mse_tail_ccdf.pdf"
    png = PROJECT / "figures" / "attack_mse_tail_ccdf.png"
    metadata = {
        "Title": "Empirical attack-window MSE complementary CDF",
        "Creator": "paper1_manuscript/scripts/generate_results.py",
        "CreationDate": None,
        "ModDate": None,
    }
    figure.savefig(pdf, metadata=metadata)
    figure.savefig(png, dpi=300)
    plt.close(figure)

    csv_path = PROJECT / "tables" / "attack_mse_ccdf_data.csv"
    write_csv(csv_path, ccdf_rows)
    return [pdf, png, csv_path]


def read_baldoni_confirmation() -> tuple[str, ...]:
    report = subprocess.check_output(
        ["git", "show", f"{BALDONI_SOURCE_COMMIT}:{BALDONI_SOURCE_PATH}"],
        cwd=REPOSITORY,
        text=True,
        encoding="utf-8",
    )
    report_sha256 = hashlib.sha256(report.encode("utf-8")).hexdigest()
    if report_sha256 != BALDONI_SOURCE_SHA256:
        raise ValueError("The pinned Baldoni confirmation report hash does not match")

    def table_row(contains: str) -> list[str]:
        for line in report.splitlines():
            if line.strip().startswith("|") and contains in line:
                return [cell.strip() for cell in line.strip().strip("|").split("|")]
        raise ValueError(f"Could not find Baldoni report table row containing: {contains}")

    no_repeat_results = table_row("A 禁重复四态")
    baldoni_results = table_row("C Baldoni 六矩阵适配")
    no_repeat_health = table_row("不稳定 A")
    baldoni_health = table_row("不稳定 C")
    comparison = re.search(
        r"A−C 为 \*\*([+−-]?\d+\.\d+) 个百分点\*\*，"
        r"锁定的 95% 分层批次 bootstrap 区间为 \*\*"
        r"\[([+−-]?\d+\.\d+), ([+−-]?\d+\.\d+)\] 个百分点\*\*",
        report,
    )
    path_count = re.search(r"每臂合计 ([\d,]+) 条", report)
    if not comparison or not path_count:
        raise ValueError("Could not parse the locked Baldoni comparison summary")

    def clean_number(value: str) -> str:
        return value.replace("−", "-").replace("+", "")

    return (
        clean_number(no_repeat_results[1].removesuffix("%")),
        clean_number(baldoni_results[1].removesuffix("%")),
        clean_number(comparison.group(1)),
        clean_number(comparison.group(2)),
        clean_number(comparison.group(3)),
        path_count.group(1),
        no_repeat_health[3].removesuffix("%"),
        baldoni_health[3].removesuffix("%"),
        report_sha256,
    )


def write_baldoni_table() -> tuple[Path, dict[str, str]]:
    (no_repeat_rate, baldoni_rate, difference, lower, upper, paths,
     no_repeat_fwer, baldoni_fwer, source_sha256) = read_baldoni_confirmation()
    output = PROJECT / "tables" / "baldoni_adaptation.tex"
    lines = [
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{lrrr}",
        r"\toprule",
        r"Method & Attack paths & Three-packet detection (\%) & Healthy FWER (\%) \\",
        r"\midrule",
        f"No-repeat & {paths} & {no_repeat_rate} & {no_repeat_fwer}" + LATEX_ROW_END,
        f"Baldoni sender-local adaptation & {paths} & {baldoni_rate} & {baldoni_fwer}" + LATEX_ROW_END,
        r"\addlinespace",
        r"\multicolumn{4}{l}{No-repeat minus adaptation: "
        rf"+{difference} pp (95\% CI: +{lower}, +{upper})" + "}" + LATEX_ROW_END,
        r"\bottomrule",
        r"\end{tabular}%",
        "}",
        "",
    ]
    output.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    source = {
        "commit": BALDONI_SOURCE_COMMIT,
        "path": BALDONI_SOURCE_PATH,
        "sha256": source_sha256,
    }
    return output, source


def main() -> None:
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    if lock.get("seed_namespace_root") != [20261130, 883701, 42]:
        raise ValueError("The result lock does not identify split42")
    if not CONFIRM.is_dir() or CONFIRM.name != "confirm_split42":
        raise FileNotFoundError("The frozen confirm_split42 directory is unavailable")

    run_receipt_path = CONFIRM / "HALF_AMPLITUDE_CONFIRM_RECEIPT.json"
    summary_receipt_path = CONFIRM / "HALF_AMPLITUDE_SUMMARY_RECEIPT.json"
    source_names = (
        "HALF_AMPLITUDE_CONFIRM_COMPARISONS.csv",
        "HALF_AMPLITUDE_CONFIRM_SCENES.csv",
        "HALF_AMPLITUDE_CONFIRM_HEALTH.csv",
        "HALF_AMPLITUDE_CONFIRM_MSE.csv",
        "HALF_AMPLITUDE_CONFIRM_EVENT_PAIRS.csv",
        "HALF_AMPLITUDE_CONFIRM_PATHS.csv",
        "HALF_AMPLITUDE_CONFIRM_RECEIPT.json",
        "HALF_AMPLITUDE_SUMMARY_RECEIPT.json",
    )
    for source_name in source_names:
        if not (CONFIRM / source_name).is_file():
            raise FileNotFoundError(CONFIRM / source_name)

    run_receipt = json.loads(run_receipt_path.read_text(encoding="utf-8"))
    summary_receipt = json.loads(summary_receipt_path.read_text(encoding="utf-8"))
    if run_receipt.get("status") != "PASS_independent_half_amplitude_confirmation_run":
        raise ValueError("The split42 execution receipt is not a complete passing run")
    if run_receipt.get("namespace_root") != [20261130, 883701, 42]:
        raise ValueError("The execution receipt does not identify namespace42")
    if run_receipt.get("lock_sha256") != sha256(LOCK):
        raise ValueError("The execution receipt references a different lock")
    if summary_receipt.get("status") != "PASS_locked_confirmation_summary":
        raise ValueError("The split42 summary receipt is not a complete locked summary")
    if summary_receipt.get("lock_sha256") != sha256(LOCK):
        raise ValueError("The summary receipt references a different lock")
    if summary_receipt.get("run_receipt_sha256") != sha256(run_receipt_path):
        raise ValueError("The summary receipt references a different execution receipt")
    for source_name in source_names[:6]:
        expected_sha = summary_receipt["outputs"][source_name]["sha256"]
        if sha256(CONFIRM / source_name) != expected_sha:
            raise ValueError(f"Frozen split42 summary hash mismatch: {source_name}")

    PROJECT.joinpath("tables").mkdir(exist_ok=True)
    PROJECT.joinpath("figures").mkdir(exist_ok=True)
    path_rows = read_csv("HALF_AMPLITUDE_CONFIRM_PATHS.csv")
    scenes = read_csv("HALF_AMPLITUDE_CONFIRM_SCENES.csv")
    directions = tuple(dict.fromkeys(
        float(scene["angle_degrees"])
        for scene in lock["scenario_order"]
    ))
    scene_count = len({row["scene"] for row in scenes})
    if len(path_rows) != scene_count * int(scenes[0]["paths"]) * len(ARMS):
        raise ValueError(f"Unexpected path-row count in split42: {len(path_rows)}")

    outputs = [
        write_primary_table(
            scenes,
            read_csv("HALF_AMPLITUDE_CONFIRM_COMPARISONS.csv"),
            scene_count,
        ),
        write_health_table(read_csv("HALF_AMPLITUDE_CONFIRM_HEALTH.csv")),
    ]
    directional_data = build_direction_data(path_rows, directions)
    direction_tex, direction_csv = write_direction_table(directional_data, directions)
    outputs.extend([direction_tex, direction_csv])
    mse_rows = read_csv("HALF_AMPLITUDE_CONFIRM_MSE.csv")
    outputs.append(write_estimation_table(
        mse_rows,
        read_csv("HALF_AMPLITUDE_CONFIRM_EVENT_PAIRS.csv"),
    ))
    outputs.extend(write_direction_figure(directional_data, directions))
    outputs.extend(write_attack_mse_ccdf(path_rows, mse_rows))
    baldoni_table, baldoni_source = write_baldoni_table()
    outputs.append(baldoni_table)

    manifest = {
        "status": "PASS_split42_only_result_generation",
        "confirmation_directory": CONFIRM.name,
        "confirmation_lock_path": str(LOCK.relative_to(REPOSITORY)),
        "confirmation_lock_sha256": sha256(LOCK),
        "confirmation_namespace": lock["seed_namespace_root"],
        "scenario_order": lock["scenario_order"],
        "W5_source_hashes": lock["W5_source_hashes"],
        "source_files": {
            name: {"sha256": sha256(CONFIRM / name), "bytes": (CONFIRM / name).stat().st_size}
            for name in source_names
        },
        "external_comparison_source": baldoni_source,
        "execution_receipt_sha256": sha256(run_receipt_path),
        "summary_receipt_sha256": sha256(summary_receipt_path),
        "outputs": {
            str(path.relative_to(PROJECT)): {"sha256": sha256(path), "bytes": path.stat().st_size}
            for path in outputs
        },
        "path_rows_consumed": len(path_rows),
        "arms": list(ARMS),
    }
    manifest_path = PROJECT / "tables" / "GENERATION_MANIFEST.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                             encoding="utf-8", newline="\n")
    print(json.dumps({
        "status": manifest["status"],
        "path_rows_consumed": len(path_rows),
        "outputs": list(manifest["outputs"]),
        "lock_sha256": manifest["confirmation_lock_sha256"],
    }, indent=2))


if __name__ == "__main__":
    main()
