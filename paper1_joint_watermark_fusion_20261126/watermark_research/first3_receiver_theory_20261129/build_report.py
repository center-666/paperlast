"""Generate the research report from persisted machine-readable audit outputs."""
import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def rows(name):
    with (HERE/name).open(encoding="utf-8",newline="") as stream:
        return list(csv.DictReader(stream))


def probability(miss):
    value = float(miss)
    if value < 1e-12:
        return f"1 − {value:.3e}"
    return f"{100*(1-value):.6f}%"


def main():
    margins = rows("SENDER_MARGINS.csv")
    comparisons = rows("THEORY_VS_EXISTING_CONFIRMATION.csv")
    signals = rows("PROBABILITY_BY_SENDER_DIRECTION.csv")
    robust = rows("PROJECTED_MISMATCH_BOUNDS.csv")
    run = json.loads((HERE/"RUN.json").read_text(encoding="utf-8"))
    verify = json.loads((HERE/"VERIFY.json").read_text(encoding="utf-8"))
    main_result = next(row for row in comparisons if (
        row["dataset"],row["model"],row["direction"]) == ("Baldoni_split40","unstable","all"))
    body = [
        "# 前三报文理论与实际接收器核验",
        "",
        "日期为 2026-11-29。输入版本为研究分支 31a5a4d 与冻结 W5 工作树 b5d2bb9。",
        "",
        "## 首页判断",
        "",
        f"已把第三份受扰报文时的实际匹配投影接到前三报文早检端点。使用 split40 的冻结阈值，"
        f"不稳定模型登记六格等权的早检概率期望下界为 **{probability(main_result['endpoint_equal_weight_miss_upper_worst_keys'])}**。"
        f"该界对每格的合法三态取最坏情形。进一步使用冻结密钥过程的已知均匀三态分布，"
        f"下界为 **{probability(main_result['endpoint_equal_weight_miss_upper_random_keys'])}**。"
        f"登记方向、发送端和合法三态全部取最差情形时，逐边下界仍为 **{probability(main_result['worst_sender_direction_miss_upper'])}**。",
        "",
        "第三拍扫描已包含真实起点模板，真实均值在名义模板列空间内。八拍窗口中五份健康报文因此可以明确纳入推导。"
        "概率结论使用第三拍单窗事件包含关系，允许前三拍统计量相关。推导与假设见 [完整理论](THEORY_ZH.md)。",
        "",
        "按实际模板投影建立的确定性输入演化失配界也通过核验。表中小幅偏差只作用于编码域输入传播矩阵。"
        "物理噪声、白化、模板和阈值采用冻结版本。本轮计算足以形成名义早检概率命题及投影失配充分条件。",
        "",
        "## 前三报文的接口",
        "",
        "| 受扰报文 | 当前决策拍 | 八拍报文范围 | 健康／受扰份数 | 真实起点偏移 | 实际扫描偏移 | 真实模板秩 |",
        "|---|---|---|---|---:|---|---:|",
        "| 第一份 | t₀ | t₀−7 至 t₀ | 7／1 | 7 | 0–7 | 2 |",
        "| 第二份 | t₀+1 | t₀−6 至 t₀+1 | 6／2 | 6 | 0–7 | 2 |",
        "| 第三份 | t₀+2 | t₀−5 至 t₀+2 | 5／3 | 5 | 0–7 | 2 |",
        "",
        "本表覆盖起点 50 和 65。原始报文共16维，四重叠残差共32维，有效白化支撑为14维。"
        "时标和起点列表见 [接口表](TIMING_AND_TEMPLATES.csv)，逐发送端前三拍秩与裕量见 "
        "[逐拍模板表](FIRST123_TEMPLATE_MARGINS.csv)。",
        "",
        "## 六发送端的信号与幅值",
        "",
        "下表节点编号从1起算，CSV另保留零起算编号。m₃² 是相对起点输入范数平方的最小系数，"
        "η₃ 是相对前三份编码域输入总能量的最小系数。λ* 在该发送端三个登记方向和36种合法三态中取最小值。"
        "概率采用各模型 split40 阈值，表内幅值范围来自原始登记输入。",
        "",
        "| 模型 | 发送端 | m₃² | η₃ | 登记起点幅值范围 | λ* | 最差方向、密钥逐边概率下界 |",
        "|---|---:|---:|---:|---|---:|---|",
    ]
    for row in margins:
        selected = [r for r in signals if r["dataset"]=="Baldoni_split40"
                    and r["model"]==row["model"] and r["sender_one_based"]==row["sender_one_based"]]
        amplitude = [float(r["onset_amplitude"]) for r in selected]
        label = "不稳定" if row["model"]=="unstable" else "稳定"
        body.append(
            f"| {label} | {row['sender_one_based']} | {float(row['m3_squared']):.6f} | "
            f"{float(row['eta3_input_energy']):.6f} | {min(amplitude):.3f}–{max(amplitude):.3f} | "
            f"{min(float(r['lambda_registered_direction_worst_key']) for r in selected):.6f} | "
            f"{probability(max(float(r['miss_upper_registered_direction_worst_key']) for r in selected))} |")
    body += [
        "",
        "正性由满列秩证明保证。有限阈值下的高检出依赖输入幅值。按 W5 阈值，"
        "保证任意方向至少99%早检所需的逐发送端起点幅值门槛，不稳定模型约为4.893–5.627，"
        "稳定模型约为5.318–6.158，详见 [裕量表](SENDER_MARGINS.csv)。",
        "",
        "起点前健康报文产生的边界信号也使全部64个四态三元组的真实模板满秩。"
        "禁重复允许集合提高了最坏能量系数。持续受扰窗口中的严格两拍转移性质仍由原理论支撑。"
        "早期正性的来源和禁重复带来的定量增益在 [理论第3节](THEORY_ZH.md) 中分别推导。",
        "",
        "## 理论下界与已有独立实测",
        "",
        "下界对应逐路径六边检出比例再按场景等权的期望。左侧理论列对每格取最坏合法密钥，"
        "右侧理论列再对登记密钥分布取平均。独立物理路径数为每个模型的总数。",
        "",
        "| 已有数据集 | 模型 | 阈值 | 最坏密钥的期望下界 | 密钥平均的期望下界 | 经验早检率 | 独立物理路径 |",
        "|---|---|---:|---|---|---:|---:|",
    ]
    for row in comparisons:
        if row["direction"]!="all":
            continue
        label = "不稳定" if row["model"]=="unstable" else "稳定"
        body.append(
            f"| {row['dataset']} | {label} | {float(row['threshold']):.6f} | "
            f"{probability(row['endpoint_equal_weight_miss_upper_worst_keys'])} | "
            f"{probability(row['endpoint_equal_weight_miss_upper_random_keys'])} | "
            f"{100*float(row['empirical_early_link_rate']):.6f}% | {row['independent_physical_paths']} |")
    legacy = [r for r in signals if r["dataset"]=="Baldoni_split40" and r["model"]=="unstable"]
    legacy_miss = np.mean([float(r["miss_upper_legacy_last_pair"]) for r in legacy])
    body += [
        "",
        f"在同一 split40 不稳定登记集上，仅沿用最后两拍的旧信号压缩界，"
        f"等权期望下界为 {probability(legacy_miss)}。"
        "实际混合八拍真实模板给出的下界更紧，见 "
        "[逐发送端、方向概率表](PROBABILITY_BY_SENDER_DIRECTION.csv)。",
        "",
        "split22 的不稳定模型仍保留1次前三报文未检出的边记录，经验率为99.997287%。"
        "理论界约束概率期望，有限样本率可低于该下界。稳定模型用1−ε表示，"
        "避免把极小的非零漏检上界显示成严格必检。上述确认均是既有数据，推导是在解封后补充。",
        "",
        "## 只改变输入传播矩阵的投影失配",
        "",
        "采用输入传播 D+Δ，误差集合为 ‖Δ‖₂≤ε‖D‖₂。"
        "固定接收器真实起点投影，按解析范数界处理所有矩阵方向。"
        "下表仍采用 split40 阈值和登记幅值，各行是确定性推导结果。",
        "",
        "| 模型 | ε | 最差发送端、方向、密钥下界 | 场景等权、最坏密钥下界 | 场景等权、密钥平均下界 |",
        "|---|---:|---|---|---|",
    ]
    for model in ("unstable","stable"):
        for epsilon in (0.0,0.01,0.02,0.05):
            selected = [r for r in robust if r["dataset"]=="Baldoni_split40"
                        and r["model"]==model and float(r["relative_D_error"])==epsilon]
            worst = [float(r["miss_upper_registered_direction_worst_key"]) for r in selected]
            average = [float(r["miss_upper_uniform_key_average"]) for r in selected]
            label = "不稳定" if model=="unstable" else "稳定"
            body.append(
                f"| {label} | {100*epsilon:.0f}% | {probability(max(worst))} | "
                f"{probability(np.mean(worst))} | {probability(np.mean(average))} |")
    body += [
        "",
        "例如2%相对输入传播偏差下，不稳定登记集最差逐边下界仍约为99.8077%，"
        "场景等权、最坏密钥下界约为99.9842%。"
        "该误差集合约束编码域输入演化，物理系统、量测协方差和接收器均采用冻结真模型。"
        "完整误差参数与推导见 [实际投影失配表](PROJECTED_MISMATCH_BOUNDS.csv) 和 [理论第5节](THEORY_ZH.md)。",
        "",
        "## 实现核验与报告更正",
        "",
        f"- 从旧 W5 split16 重放 {run['replayed_existing_physical_paths']} 条物理路径，"
        f"共核对 {run['direct_scores_replayed']} 个前三拍分数。独立差分白化与直接最小二乘对冻结内核的最大绝对误差为 "
        f"{run['maximum_errors']['direct_score_absolute_error']:.3e}，最大相对误差为 "
        f"{run['maximum_errors']['direct_score_relative_error']:.3e}。",
        f"- 共 {run['compiled_rank_two_true_suffix_checks']} 个第三拍合法模板通过内核实际秩判据，"
        f"12个场景通过未来报文与未来密钥修改后的过去分数不变检查。"
        "旧路径早检掩码与归档逐项一致。",
        f"- 第二份分析程序仅读取归档矩阵，重新构造白化与全部432个合法三态信号矩阵。"
        f"另外用二维高斯圆盘积分独立复核 {verify['noncentral_cdf_independent_gaussian_integrals']} 个非中心概率，"
        f"相对误差最大为 {verify['maximum_cdf_relative_error']:.3e}。",
        "- FIRST_BATCH_RESULTS_ZH.md 首页和正文已统一为主格 T−统一权重的活动拍差 "
        "**+0.04243 [−0.00424, +0.08726]**。机器表精确值为0.04243450679055538，"
        "因此正文原先的0.04244也按同一五位小数精度订正。来源见 [更正收据](REPORT_CORRECTION.json)。",
        "",
        "## 复算与交付",
        "",
        f"运行环境为 Python {run['python']}、NumPy {run['numpy']}、SciPy {run['scipy']}。"
        "输入和输出 SHA-256、源文件校验、执行版本分别见 [RUN.json](RUN.json) 和 [VERIFY.json](VERIFY.json)。",
        "",
        "默认从当前研究仓库的同级 paperlast-watermark-w1 工作树读取原冻结 W5 源码和归档。"
        "其他位置可设置 W5_ROOT 为该工作树根目录。仅复核保存的矩阵和概率时可直接运行 verify_first3.py。",
        "",
        "~~~powershell",
        "$env:PYTHONUTF8 = '1'",
        "$env:PYTHONDONTWRITEBYTECODE = '1'",
        "$env:OPENBLAS_NUM_THREADS = '1'",
        "# 在本目录运行，必要时设置 W5_ROOT",
        f"uv run --with numpy=={run['numpy']} --with scipy=={run['scipy']} --with mpmath python -B analyze_first3.py",
        f"uv run --with numpy=={run['numpy']} --with scipy=={run['scipy']} python -B verify_first3.py",
        f"uv run --with numpy=={run['numpy']} python -B build_report.py",
        "~~~",
        "",
        "本轮完成名义三报文接收器概率连接，并给出限定输入演化误差集合下的实际投影界。"
        "这些结果可以整理为理论补充，已有水印和 T 的独立实证继续作为系统验证。"
        "数值常数采用双精度计算，正式命题以完整假设和解析不等式为准。",
        "",
    ]
    (HERE/"RESULTS_ZH.md").write_text("\n".join(body),encoding="utf-8",newline="\n")
    print(HERE/"RESULTS_ZH.md")


if __name__=="__main__":
    main()
