"""Export the main13 source diff and configuration-to-result verification table."""

import csv
import hashlib
import json
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/main13"
BASELINE = "33ca77e"
CONTROL = "results/unified_half_amplitude_20261208"
PERIODIC = "results/final_phase_trials_20261208"
WEIGHTED = "results/weighted_045_main13"
ZHOU = "review_audit_20261210/zhou_multiplicative_adaptation"
SATURATION = "results/innovation_saturation_review"


def read_csv(name):
    with (OUT / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def mse(value):
    value = float(value)
    return f"{value:.4f}" if value < 1 else f"{value:.2f}" if value < 100 else f"{value:.1f}"


def main():
    audit = json.loads((OUT / "FINAL_AUDIT.json").read_bytes())
    summary = json.loads((OUT / "SUMMARY.json").read_bytes())
    two = json.loads((ROOT / "results/two_state_main13/SUMMARY.json").read_bytes())
    rows = []
    inputs = set()

    def add(item, config, files, target, value, verification):
        for filename in files:
            assert (ROOT / filename).is_file(), filename
            inputs.add(filename)
        rows.append(dict(item=item, configuration=config, result_files=" | ".join(files),
                         manuscript_target=target, displayed_value=value, verification=verification))

    for row in read_csv("DETECTION.csv"):
        method = row["method"]
        folder = {"Weighted": WEIGHTED, "Periodic": PERIODIC, "Zhou": ZHOU}.get(method, CONTROL)
        if method == "Zhou":
            files = [f"{folder}/protocol_and_results.json", f"{folder}/scene_summary.csv"]
        else:
            prefix = "periodic_" if method == "Periodic" else ""
            files = [f"{folder}/{prefix}validation.npz"]
            files += [f"{folder}/{prefix}scene_{scene}.npz" for scene in range(6)]
            if method == "Weighted":
                files += [f"{folder}/PROTOCOL.json", f"{folder}/calibration.npz"]
            elif method == "Periodic":
                files += [f"{folder}/THRESHOLDS.json", f"{folder}/PHASE_RECEIPT.json"]
            else:
                files += [f"{folder}/PROTOCOL.json", f"{folder}/THRESHOLDS.json"]
        config = "6144 attacks, six equal direction-onset groups, 8192 calibration + 8192 validation, L=8, amplitude=0.5"
        if method == "Weighted":
            config += ", opposite=0.45, each side=0.275, probability floor=0.05"
        if method == "Periodic":
            config += ", one uniform initial phase per trial shared across six senders"
        if method == "Fibonacci":
            config += ", signed-permutation schedule with common GLRT"
        values = f'tau={float(row["threshold"]):.2f}, FAR={100*float(row["far"]):.2f}%'
        values += ", " + ", ".join(f'{key}={100*float(row[key]):.2f}%' for key in ("zero", "minus45", "plus45", "overall"))
        add(f"Detection {method}", config, files, "Table 1, Figure 5, Section 5.2", values,
            "Equal mean of directions. Per-link cumulative event averaged inside complete physical trials. Main audit checks rendered numbers.")

    for row in read_csv("FUSION.csv"):
        method = row["method"]
        if method == "Zhou":
            files = [f"{ZHOU}/trial_fusion_metrics.npz", f"{ZHOU}/protocol_and_results.json"]
        elif method == "Saturation":
            files = [f"{SATURATION}/attack.npz", f"{SATURATION}/SUMMARY.json", f"{SATURATION}/PROTOCOL.json"]
        else:
            folder = {"Weighted": WEIGHTED, "Periodic": PERIODIC}.get(method, CONTROL)
            prefix = "periodic_" if method == "Periodic" else ""
            files = [f"{folder}/{prefix}scene_{scene}.npz" for scene in range(6)]
        config = "Squared two-state error norm averaged over receivers 0,2,14,15,17. k52 uses 3072 onset-50 trials. Attack mean covers 60 steps. Recovery ends at k149."
        values = ", ".join(f"{key}={mse(row[key])}" for key in ("k52", "attack_mean", "attack_max", "recovery"))
        add(f"Fusion {method}", config, files, "Table 2, Figure 6, Section 5.3", values,
            "Observed max is maximum trial-average attack MSE. Figure arrays and table cells use the same assembled data.")

    add("Weighted gain and objective", "Paired complete trials, stratified by six conditions, 10000 resamples",
        ["results/main13/SUMMARY.json", "results/main13/figure_data.npz"], "Abstract, Section 5.2",
        "83.04% to 85.98%, +2.94 pp, interval [2.49,3.36] pp, Phi 0.660 to 0.701",
        "Recomputed from the new weighted arm and original uniform outcomes. Endpoint derivative minimum eigenvalue is positive.")
    add("Two-state comparison", "One successor versus three. Link-specific event. Early MSE covers onset through onset+2 over all 6144 trials.",
        ["results/two_state_main13/SUMMARY.json"] + [f"results/two_state_main13/scene_{s}.npz" for s in range(6)],
        "Section 5.1, Supplement S2", "95.05% versus 85.98%, two minus four +9.07 pp [8.68,9.46], MSE 0.07497 versus 0.07962",
        "Independent reconstruction from saved link indicators and early error arrays. Replaces the previous mixed-event comparison.")
    add("Zhou matrix and energy", "M=(2I+beta beta^T)/sqrt(40404), beta covariance 100I. Equal coded-channel attack energy.",
        [f"{ZHOU}/matrix_scale_audit.json", f"{ZHOU}/protocol_and_results.json"], "Section 5.2, Supplement S1",
        "Decoder singular values 0.00995 to 16.96. Decoded energy ratio 0.9996 [0.9909,1.0083].",
        "Expected M^T M equals I. Upper singular-value endpoint is an observed sample maximum. Coding-interface adaptation.")
    add("Residual geometry", "D=diag(1,t), H=I, Q=I, measurement noise 0.5I. All twelve transitions. Fully affected eight-packet energy coordinates.",
        ["watermark_novelty_20261210/geometry_information_scan.csv", "watermark_novelty_20261210/geometry_scan_protocol.json"],
        "Figure 4, Section 5.1", "t=1.5 equal-energy information axial 0.502, rotated 0.535. Singular rotated pair at t=3+2sqrt(2).",
        "Replots existing deterministic enumeration. Two-packet, two-packet-suffix, and fully affected eight-packet windows are explicitly distinguished.")
    add("Fixed-system information", "8748 no-repeat words and seven onsets per link. Full parity whitening.",
        ["review_audit_20261210/explicit_whitened_bound/explicit_whitened_bound.json"],
        "Theorem 2, Section 5.1, Supplement S4/Table S2", "Main-link matrix bounds 0.658 to 0.980, information 0.991 to 1.327. Four-dimensional certificate 0.861 and 1.293.",
        "Saved identities, minimum matrix slacks, and enumerated eigenvalues. Four-dimensional sensor covariance is 0.25I.")
    add("Fibonacci innovation detector", "Same source-inspired schedule and measurement-sharing estimator, separate Kalman innovation detector",
        ["review_audit_20261210/detector_controls.json", "review_audit_20261210/detector_control_trials.npz"],
        "Section 5.3, Supplement S1", "56.53% detection, 4.92% FAR. Common GLRT row 69.81%.",
        "Separate detector result. Main table and Figure 5 use common GLRT.")
    add("Amplitude sensitivity", "Earlier fixed p=0.4605400093. 1536 trials, 256 per direction-onset group.",
        ["review_audit_20261210/amplitude_trial_rates.csv", "review_audit_20261210/amplitude_trial_rates.npz"],
        "Supplement S2/Table S1", "Six direction-specific rows copied from saved results.",
        "Main audit verifies rendered rows. This setting is explicitly identified in Supplement S2.")
    add("Missing reports", "Earlier fixed weight, skip incomplete windows. 8192 calibration and validation each. 1536 attacks per loss setting.",
        ["review_audit_20261210/missing_window_rates.json"], "Section 5.3, Supplement S3",
        "5%/10% loss gives 60.19%/42.27% detection, valid windows 66.44%/43.23%, FAR 5.13%/5.63%.",
        "Retained sensitivity results. The 10% loss validation estimate exceeds its nominal FAR target.")
    add("Representative trajectory", "Main scene 0, trial 730, selected by maximum IID trial-average attack MSE",
        ["results/main13/FIG6_SELECTION.json", "results/main13/FIG6_TRAJECTORY.csv"], "Figure 7, Section 5.3",
        "34 to 17, identity repeats k99 through 106, score 2.28 below 22.13, instantaneous MSE 254.8 versus 0.0208.",
        "Weighted score and error independently re-evaluated with p=0.45. Historical result-file prefix FIG6 corresponds to current Figure 7.")
    add("Complementary and nonclosed systems", "Separate fixed-system information checks",
        ["review_audit_20261210/complementary_4d_fusion/complementary_4d_fusion.json", "review_audit_20261210/nonclosed_finite_window_certificate.json"],
        "Supplement S4", "Posterior trace 2.449 to 0.888. Nonclosed example relative residual 0.064 and information 0.200.",
        "Complementary-measurement example is a one-step covariance calculation. Nonclosed example uses the general finite-window rank criterion.")

    csv_path = ROOT / "MAIN13_EVIDENCE_CHECK.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    heading = "# main_2_3_13 配置与证据核对表\n\n"
    heading += "日期为 2026-12-11，修订基线提交为 33ca77e。CSV 保存每项配置、结果文件、正文位置和核验说明，SHA256 文件记录对应输入指纹。\n\n"
    heading += "主检出指标先对每条链路的前三拍严格超阈值事件取指示量，在每次物理试验内平均六链路，再平均各试验和六个等规模条件。FAR 统计全部监测时刻与链路的轨迹级至少一次超阈值事件。\n\n"
    heading += "| 对象 | 配置 | 原始结果文件 | 表图与正文位置 | 显示值 | 核验依据 |\n|---|---|---|---|---|---|\n"
    for row in rows:
        heading += "| " + " | ".join(str(v).replace("|", "<br>") for v in row.values()) + " |\n"
    (ROOT / "MAIN13_EVIDENCE_CHECK.md").write_text(heading, encoding="utf-8")

    source_files = subprocess.check_output(["git", "diff", "--name-only", BASELINE, "--", "."], cwd=ROOT, encoding="utf-8").splitlines()
    # Git paths are rooted at the repository top, whereas the paper is a subdirectory.
    repo = Path(subprocess.check_output(["git", "rev-parse", "--show-toplevel"], cwd=ROOT, encoding="utf-8").strip())
    source_paths = [repo / p for p in source_files if Path(p).suffix in (".tex", ".bib", ".py", ".ps1")]
    source_paths += [ROOT / p for p in (
        "scripts/run_weighted_045.py", "scripts/confirm_two_state_main13.py",
        "scripts/generate_main13_results.py", "scripts/audit_main13.py",
        "scripts/export_main13_evidence.py", "scripts/validate_watermark_geometry.py",
        "build_main_2_3_13.ps1", "supplement_main_2_3_13.tex")]
    source_paths = sorted(set(source_paths))
    patch = bytearray()
    tracked = set(subprocess.check_output(["git", "ls-files", "--full-name"], cwd=ROOT, encoding="utf-8").splitlines())
    for path in source_paths:
        relative = path.relative_to(repo).as_posix()
        if relative in tracked:
            patch.extend(subprocess.check_output(["git", "diff", "--no-ext-diff", BASELINE, "--", str(path)], cwd=ROOT))
        else:
            content = path.read_text(encoding="utf-8").splitlines()
            patch.extend((f"diff --git a/{relative} b/{relative}\nnew file mode 100644\n--- /dev/null\n+++ b/{relative}\n@@ -0,0 +1,{len(content)} @@\n" + "\n".join("+" + line for line in content) + "\n").encode("utf-8"))
    (ROOT / "main_2_3_13_source.diff").write_bytes(patch)

    inputs.update(str(p.relative_to(ROOT)).replace("\\", "/") for p in source_paths)
    inputs.update(["main_2_3_13.pdf", "supplement_main_2_3_13.pdf", "refs.bib", "results/main13/FINAL_AUDIT.json"])
    hashes = {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in sorted(inputs)}
    (OUT / "FILE_SHA256.json").write_text(json.dumps(hashes, indent=2) + "\n", encoding="utf-8")

    report = f"""# main_2_3_13 修订核查报告

日期为 2026-12-11，基线提交为 33ca77e，工作分支为 jfi-review-20261210。

## 数据与协议

- 按任务书采用直接转移上限 p=0.45，侧向概率为 0.275。加权单臂复用原有 6,144 次物理试验，并单独完成 8,192 次校准及 8,192 次健康验证。三拍检出率为 85.98%，均匀方案为 83.04%，配对增益为 2.94 个百分点，95% 区间为 [2.49,3.36] 个百分点。验证 FAR 为 5.13%。
- Zhou 的三方向检出率为 30.91%、88.94%、26.15%，等权均值为 48.67%。正文与 Table 1 均增加或明确 −45° 口径。矩阵公式、奇异值样本范围和解码能量均有结果文件对应。
- 周期对照采用每次试验抽取一次均匀初相、六发送端共享的协议，三拍检出率为 78.71%，k=52 MSE 为 0.0707，攻击窗均值为 0.0573，最大试验均值为 0.0754。
- Fibonacci 主表采用签名置换调度与共同 GLRT，检出率为 69.81%。源式创新检测器的独立结果为 56.53%，FAR 为 4.92%。
- 二态历史比较曾混用任意链路事件与链路平均事件。本轮按统一指标重新计算，二态为 95.05%，当前四态为 85.98%。二态减四态为 9.07 个百分点，95% 区间为 [8.68,9.46]。前期 MSE 分别为 0.07497、0.07962，时间窗及试验集合均已写明。四态的最小状态数结论以每态三个后继分支的设计要求为前提。

## 正文与图表

- 引言计 {audit['introduction_word_count']} 个英文正文词，摘要计 {audit['abstract_word_count']} 个英文正文词。词数统计排除数学表达式与引用命令。正文按六节组织，保留两条主要理论结果、一个检测概率推论与门控误差应用命题。
- Theorem 2 直接陈述矩阵信息界，提取矩阵在证明中定义。检测概率结果合并为 Corollary 1，门控结果编号为 Proposition 3。
- Figure 4 图例已在图内，八拍能量图明确采用完整受攻窗口。Figures 5、6 与 Tables 1、2 由同一汇总程序生成。Fibonacci 和 Zhou 的图内引用分别为 [24]、[18]。
- 两态重算、Zhou 的方向均值与周期相位均可追溯。较早网络方向比较的统计值移出本轮主实验叙述，当前主图的确定性信息比较用于说明几何与白化信息的评价边界。
- 生成具有 S1–S4 和 Tables S1–S2 的独立补充材料。S2 的幅值结果与 S3 的丢包结果沿用此前固定参数，明确标示其参数与样本量。10% 丢包验证 FAR 为 5.63%，已如实说明。四维互补量测结果为一步后验协方差计算，四维信息界为另一固定模型的枚举证书。

## 编译验收

- 主稿为 {audit['pages']} 页，补充材料为 {audit['supplement_pages']} 页。主稿较此前 10–11 页的篇幅目标多 1 页。
- {audit['references']} 篇参考文献首次出现编号为连续 1–34，零孤儿条目，零未解析交叉引用。Gallo 卷号为 177，Huang 卷号为 184，Horn 作者名为 R. A. Horn。
- 禁用术语检查通过，检查对象包含主稿源码、主稿 PDF 及补充材料。Overfull hbox 为 0，主稿保留 {audit['underfull_boxes']} 处 Underfull 排版提示。
- 全部七张图和两张表位于参考文献之前。已目视核对关键页面的图例、完整方法标签、算法循环、两张表和补充材料表格。

## 复算入口

在稿件目录执行以下命令可从已有结果重建表图、PDF 和核对表。

```powershell
uv run --python 3.13 --with numpy --with matplotlib python scripts/plot_bounded_geometry_scan.py
uv run --python 3.13 --with numpy --with scipy --with matplotlib --with mpmath python scripts/generate_main13_results.py
.\\build_main_2_3_13.ps1
uv run --python 3.13 --with numpy --with scipy --with matplotlib --with mpmath python scripts/audit_main13.py
uv run --python 3.13 python scripts/export_main13_evidence.py
```

本轮实际仿真入口为 scripts/run_weighted_045.py 和 scripts/confirm_two_state_main13.py。输入与结果指纹见 results/main13/FILE_SHA256.json，逐项对应关系见 MAIN13_EVIDENCE_CHECK.csv，完整文本源码差异见 main_2_3_13_source.diff。
"""
    (ROOT / "MAIN13_REVISION_REPORT_ZH.md").write_text(report, encoding="utf-8")
    print(f"Exported {len(rows)} verification rows, {len(hashes)} file hashes, {len(source_paths)} source files.")


if __name__ == "__main__":
    main()
