"""Refresh the algebra audit, result report and SHA-256 manifest without simulation."""
import csv
import hashlib
import json
from pathlib import Path
from collections import Counter

import numpy as np

import experiment

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"


def write_text_lf(path, value):
    path.write_bytes(value.replace("\r\n", "\n").encode("utf-8"))


def read_csv(name):
    with (RESULTS / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def f(value, digits=6):
    return f"{float(value):.{digits}f}"


def run():
    audit = experiment.model_audit()
    write_text_lf(RESULTS / "MODEL_AUDIT.json", json.dumps(audit, indent=2) + "\n")

    protocol_path = HERE / "PROTOCOL.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    protocol["limitations"] = (
        "Development screen only. The 12 stationary retained-set modes were independently checked "
        "and all unobservable modes are stable. Finite-horizon closed-loop trajectories use "
        "time-varying gains updated from the actual retained set. No confirmation data or parameter search."
    )
    protocol["whole_path_far_scope"] = "Maximum statistic over all scored instants on the single monitored target link 2->1; this is not a network-wide FWER over the other five directed edges."
    write_text_lf(protocol_path, json.dumps(protocol, indent=2) + "\n")

    health = read_csv("HEALTH.csv")
    attacks = read_csv("ATTACK_METRICS.csv")
    pairs = read_csv("PAIRED_MSE.csv")
    windows = read_csv("DETECTION_WINDOWS.csv")
    recursion = read_csv("RECURSION_HARM.csv")
    methods = list(experiment.METHODS)
    scenes = list(experiment.SCENES)

    rank_rows = []
    for scene_index, scene in enumerate(scenes):
        weighted_keys, two_keys = experiment.make_keys(
            experiment.N_ATTACK, experiment.SEED_ROOT + 100 + scene_index + 10_000_019)
        counters = {"passive_history": Counter(), "two_state_temporal": Counter(),
                    "four_state_temporal": Counter()}
        for trial in range(experiment.N_ATTACK):
            for tick in range(experiment.WINDOW - 1, experiment.TICKS):
                start = tick - experiment.WINDOW + 1
                for tau in range(experiment.WINDOW):
                    candidates = (
                        ("passive_history", "passive_history",
                         np.broadcast_to(np.eye(2), (experiment.WINDOW, 2, 2))),
                        ("two_state_temporal", "temporal", two_keys[trial, start:tick + 1]),
                        ("four_state_temporal", "temporal", weighted_keys[trial, start:tick + 1]),
                    )
                    for name, kind, key_path in candidates:
                        design = experiment.GEOMETRY[kind] @ experiment.build_response(kind, tau, key_path)
                        singular = np.linalg.svd(design, compute_uv=False)
                        rank = int(np.sum(singular > max(singular[0] * 1e-10, 1e-12))) if len(singular) and singular[0] else 0
                        counters[name][rank] += 1
        for detector, counts in counters.items():
            for rank, count in sorted(counts.items()):
                rank_rows.append({"scene": scene, "detector_template": detector,
                                  "state_parameter_dimension": 4, "actual_projected_rank": rank,
                                  "candidate_templates": count})
    with (RESULTS / "TEMPLATE_RANKS.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rank_rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rank_rows)

    def metric(scene, method, window, field):
        return next(row[field] for row in attacks if row["scene"] == scene and row["method"] == method and row["window"] == window)

    def rate(scene, method, window):
        return next(row["path_alarm_rate"] for row in windows if row["scene"] == scene and row["method"] == method and row["window"] == window)

    def pair(scene, method, reference, window):
        return next(row for row in pairs if row["scene"] == scene and row["method"] == method and row["reference"] == reference and row["window"] == window)

    lines = [
        "# 局部部分观测与共有量测接入结果",
        "",
        "本报告记录 2026-12-12 的小规模开发筛查。模型固定、脚本入口及门控稳定性审计见 [模型说明](MODEL_SPEC.md)，样本与随机种子见 [冻结协议](PROTOCOL.json)。统计来自本目录 `results/`，不复用上一轮 50 节点确认数据。",
        "",
        "## 固定范围",
        "",
        "三节点完全有向图，状态维数 4、量测维数 2。系统矩阵为 `diag(0.99, 1.02, 0.995, 0.98)`，`Q=0.02I₄`，`Rᵢ=0.05I₂`。节点测量 `H₁=(e₁ᵀ,e₂ᵀ)`、`H₂=(e₂ᵀ,e₃ᵀ)`、`H₃=(e₂ᵀ,e₄ᵀ)`。只攻击和门控边 2→1。每个方法独立校准，健康校准及验证各 1,024 条整路径，每个攻击方向 256 条配对路径。攻击窗口为第 16 至 27 拍，幅值 `θ=0.5`。",
        "",
        "检测分数按八个真实物理时刻逐拍计算，扫描窗口内候选起点，投影去除未知初始状态并使用完整过程/测量噪声协方差白化。被动基线使用节点 1 收到的本地、节点 2 和节点 3 全部历史。水印方法读取未修复解码记录。门控后节点 1 用原量测求和 common-G 形式更新，按每条路径当时保留的邻居集合重算时变增益。",
        "",
        "## 可观性与稳定性",
        "",
        f"目标边完整共有行空间由 `LⱼHⱼ=LᵢHᵢ=[0,1,0,0]` 构造，残差是一维。限制攻击方向到 `span(e₂,e₃)` 后，八拍空间响应秩为 {audit['eight_tick_space_attack_response_rank']}，盲维数 {audit['eight_tick_space_blind_dimension']}；节点 1 的本地及所有直连历史在基础对角模型下仍留一个 `e₃` 盲方向。重算得到 `A₁₃=0.05` 时盲维数为 1/0（空间/完整历史），`A₂₃=0.05` 时为 0/0。",
        "",
        f"对三个接收节点各自四种保留邻居集合重算稳态 Riccati/common-G 增益。12 个模式的最大误差转移诱导 2-范数为 **{audit['maximum_steady_mode_error_transition_induced_2norm']:.12f}**，最大谱半径为 **{audit['maximum_steady_mode_error_transition_spectral_radius']:.6f}**。这复现了给定自检值约 0.996502767。拒收 2→1 后节点 1 看不见 `e₃`，但对应模态系数为 0.995，仍稳定。该结论限定于当前基础模型和上述 12 个模式。",
        "",
        "基础模型完整保留全部攻击历史窗的确定性盲方向。有限噪声下的实际漏报率仍由逐路径检测结果决定。A13/A23 只用于观测秩的代数敏感性核查，本轮没有把它们扩展到估计仿真。",
        "",
        "时间模板的状态参数形式维数为 4，实际投影秩另行计算并保存于 `results/TEMPLATE_RANKS.csv`。时间分数没有把 4 直接当作卡方自由度，阈值均由整路径健康校准产生。空间残差维数为 1。",
        "",
        "## 整路径误报率",
        "",
        "目标为 5%。每条健康验证路径取单条受监测边 2→1 全部评分时刻的最大统计量。样本仅验证该目标边整路径 FAR，不代表六边网络 FWER。",
        "",
        "| 方法 | 健康校准路径 | 独立健康验证路径 | 整路径误报 | 精确 95% 区间 | 阈值 |",
        "| --- | ---: | ---: | ---: | --- | ---: |",
    ]
    for row in health:
        lines.append(f"| {row['method']} | {row['calibration_paths']} | {row['validation_paths']} | {100*float(row['far']):.2f}% | [{100*float(row['far_low95']):.2f}%, {100*float(row['far_high95']):.2f}%] | {float(row['threshold']):.4f} |")

    lines.extend(["", "## 检测及真实递推 MSE", "",
                  "MSE 是节点 1 的四维状态误差平方范数，按对应窗口对每条路径取均值后再汇总。‘完整八拍’只统计检测窗全部落在持续攻击内的评分时刻。恢复窗口为停止后的 12 拍。告警率是路径在该窗口至少一次报警的比例。"])
    lines.extend(["", "| 攻击方向 | 检测器 | 首包报警 | 前三拍报警 | 起始混合窗报警 | 完整受攻八拍窗报警 | 停止混合窗报警 | 前三拍 MSE | 12 拍攻击 MSE | 停止后 12 拍 MSE |"])
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for scene in scenes:
        for method in methods:
            lines.append(f"| {scene} | {method} | {100*float(rate(scene,method,'first_packet')):.1f}% | {100*float(rate(scene,method,'onset_first3')):.1f}% | {100*float(rate(scene,method,'onset_mixed_8window')):.1f}% | {100*float(rate(scene,method,'full_attack_8window')):.1f}% | {100*float(rate(scene,method,'stop_mixed_8window')):.1f}% | {f(metric(scene,method,'early_3','mse_mean'))} | {f(metric(scene,method,'attack_12','mse_mean'))} | {f(metric(scene,method,'recovery_12','mse_mean'))} |")

    lines.extend(["", "## 配对差", "",
                  "下表为四态双残差减参照的 MSE 差。区间按完整物理路径重抽样 5,000 次，未作多重比较调整。负数表示四态双残差 MSE 较低。"])
    lines.extend(["", "| 攻击方向 | 参照 | 前三拍差 [95% 区间] | 完整攻击差 [95% 区间] |"])
    lines.append("| --- | --- | --- | --- |")
    for scene in scenes:
        for ref in ("passive_history", "two_state_dual", "four_state_time"):
            early = pair(scene,"four_state_dual",ref,"early_3")
            attack = pair(scene,"four_state_dual",ref,"attack_12")
            lines.append(f"| {scene} | {ref} | {float(early['difference']):+.4f} [{float(early['low95']):+.4f}, {float(early['high95']):+.4f}] | {float(attack['difference']):+.4f} [{float(attack['low95']):+.4f}, {float(attack['high95']):+.4f}] |")

    lines.extend(["", "## 攻击进入估计递推的证据", "",
                  "在不门控的配对 common-G 更新中，攻击窗 MSE 均高于同一物理噪声下的无攻击轨迹。"])
    lines.extend(["", "| 攻击方向 | 攻击时 MSE | 无攻击 MSE | 配对差 [95% 区间] |"])
    lines.append("| --- | ---: | ---: | --- |")
    for row in recursion:
        if row["window"] == "attack_12":
            lines.append(f"| {row['scene']} | {f(row['attack_no_gate_mean_mse'])} | {f(row['clean_no_gate_mean_mse'])} | {float(row['paired_attack_minus_clean']):+.4f} [{float(row['low95']):+.4f}, {float(row['high95']):+.4f}] |")
    lines.extend(["", "首个全邻居更新处，三种注入经 common-G 邻居聚合增益的状态输入范数分别为 " + ", ".join(f"`{key}` {value:.4f}" for key, value in audit["full_neighbor_common_G_attack_input_norm_at_first_update"].items()) + "。这与有限历史残差盲区并存，说明未报警的非零报文污染确实进入状态更新。",
                  "",
                  "## 判断与范围",
                  "",
                  "空间分支按构造提供当前拍共有分量 `x₂` 的直接核验，非共有 `e₃` 方向不产生空间残差响应。但在相同整路径 FAR 目标下，四态双残差相对四态时间检测的前三拍报警率在三个方向上基本相同，前三拍 MSE 配对区间均包含零。本次接入没有分辨出空间分支独立的早期估计收益。",
                  "",
                  "四态双残差相对强被动历史在非共有和混合方向的前三拍 MSE 较低，共有方向差异未分辨。相对二态双残差，三种方向的前三拍 MSE 区间均包含零，完整攻击窗 MSE 点估计均较高，其中共有和混合方向的配对区间高于零。故本次小样本开发结果未建立四态相对二态或强被动的普遍估计优势，也未证明新增空间分支带来可分辨的递推改善。",
                  "",
                  "该筛查锁定了 `θ=0.5`、12 拍攻击、单一目标边及单个四维线性模型，未检验跨模型稳健性、六边网络 FWER、其他攻击幅值或部分观测变体的门控递推。结果可决定下一阶段设计，不能称为独立确认。"])
    report = HERE / "RESULTS_REPORT.md"
    write_text_lf(report, "\n".join(lines) + "\n")

    manifest = {}
    for path in sorted(HERE.glob("*.py")):
        manifest[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest["MODEL_SPEC.md"] = hashlib.sha256((HERE / "MODEL_SPEC.md").read_bytes()).hexdigest()
    manifest["README.md"] = hashlib.sha256((HERE / "README.md").read_bytes()).hexdigest()
    manifest[".gitattributes"] = hashlib.sha256((HERE / ".gitattributes").read_bytes()).hexdigest()
    manifest["RESULTS_REPORT.md"] = hashlib.sha256(report.read_bytes()).hexdigest()
    manifest["PROTOCOL.json"] = hashlib.sha256(protocol_path.read_bytes()).hexdigest()
    for path in sorted(RESULTS.iterdir()):
        if path.is_file() and path.name != "SHA256.json":
            manifest[f"results/{path.name}"] = hashlib.sha256(path.read_bytes()).hexdigest()
    write_text_lf(RESULTS / "SHA256.json", json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"report": report.name, "manifest_entries": len(manifest),
                      "stable_mode_max_induced_norm": audit["maximum_steady_mode_error_transition_induced_2norm"],
                      "blind_dimensions": audit["complete_direct_history_blind_dimension_base"],
                      "methods": len(health), "attack_scenes": len(scenes)}, indent=2))


if __name__ == "__main__":
    run()
