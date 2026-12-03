"""Build the angle-screen report directly from completed evidence files."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def percent(value):
    return f"{100 * value:.3f}%"


def pp_interval(row):
    return (
        f"{100 * row['difference']:+.3f}",
        f"[{100 * row['ci95'][0]:+.3f}, {100 * row['ci95'][1]:+.3f}]",
    )


def main():
    grid = read("ANGLE_GRID.json")
    summary = read("development_phi80/DEVELOPMENT_SUMMARY.json")
    verification = read("ANGLE_GEOMETRY_VERIFY.json")
    geometry = HERE.parent / "first3_receiver_theory_20261129" / "FROZEN_GEOMETRY.npz"
    assert digest(geometry) == grid["geometry_sha256"] == verification["geometry_sha256"]
    assert digest(HERE / "screen_angle.py") == verification["screen_script_sha256"]
    assert digest(HERE / "ANGLE_GRID.json") == verification["grid_sha256"]
    assert digest(HERE / "run_angle_development.py") == summary["source_hashes"]["runner"]
    assert digest(HERE / "ANGLE_POLICIES.json") == summary["source_hashes"]["policies"]
    archive = HERE / "development_phi80/DEVELOPMENT_PATHS.npz"
    assert digest(archive) == summary["path_archive_sha256"]

    rows = grid["all_angles"]
    reference = grid["phi90_reference"]
    best = grid["best_grid_point"]
    unrestricted = max(rows, key=lambda row: row["worst_sender_three_packet_information"])
    labels = {
        "uniform_phi90": "A 原码本、均匀禁重复",
        "schedule_phi90": "B 原码本、公共配权",
        "codebook_phi80": "补充对照，新码本、均匀禁重复",
        "joint_phi80": "C 新码本、公共配权，同时为 D 联合网格解",
    }

    lines = [
        "# 四态正交码本与调度联合设计的开发筛查",
        "",
        "## 本轮判断",
        "",
        "当前一参数码本族在本轮 W5 工作点给出了有限的几何改进。"
        "配对开发比较未观察到码本改进的早检收益。"
        "保持原码本、仅调整相反转移概率的收益再次出现。",
        "",
        "用户提出的 C 组与 D 组在本轮网格上得到同一设置。"
        "联合选择的相反转移概率仍为原公共配权概率，因此二者共用一个实验臂。"
        "增加新码本配均匀禁重复这一补充对照，形成可分离码本与调度效应的四臂因子比较。",
        "",
        "## 码本选择与代价",
        "",
        r"候选码本为 \(\mathcal R(\phi)=\{I,U,-I,-U\}\)，其中 \(U=R(\phi)\)、\(0<\phi<\pi\)。"
        r"在 \(\operatorname{sym}(D)\succeq\alpha I\) 系统类上，对全体非重复转移取最弱值、再对 \(D\) 取下确界，结果恰为",
        "",
        r"\[g_{\rm pair}(\phi)=2\alpha\min\{\sin(\phi/2),\cos(\phi/2)\}.\]",
        "",
        r"跨两对旋转的映射为 \((qU-sI)D\) 或其右乘版本，\(s,q\in\{-1,1\}\)。"
        r"因 \(U+U^\top=2\cos\phi\,I\)，其最小奇异值等于 "
        r"\(2\sin(\phi/2)\sigma_{\min}(D)\) 或 \(2\cos(\phi/2)\sigma_{\min}(D)\)。"
        r"同对相反旋转的映射为 \(\pm(UD+DU)\) 或 \(\pm2D\)，前者左乘 \(U^\top\) 后为 "
        r"\(\pm(D+U^\top DU)\)，最小奇异值至少 \(2\alpha\)。"
        r"取 \(D=\alpha I\) 达到全类下界。此证明也适用于偶数维 "
        r"\(U=\cos\phi\,I+\sin\phi\,J\)、\(J^\top=-J\)、\(J^\top J=I\)。",
        "",
        r"完整保留原 \(\sqrt2\alpha\) 类最坏保证将角度限制为 \(90^\circ\)。"
        "本轮允许适度降低两拍裕度，并优化具体 W5 接收器的三拍白化信息。",
        "",
        "本轮自行采用的探索设置为角度 30°–150°、步长 1°，"
        "概率可行区间内的 1,601 点网格，熵率损失最多 0.05 bit/步，允许边概率至少 0.05。"
        "角度筛选要求保留至少 90% 的实际 W5 六个发送端最坏两拍奇异值。"
        "该 90% 门槛是本轮的工程选择。",
        "",
        f"网格选择角度 {best['phi_degrees']:.0f}°，"
        f"相反转移概率 {best['best_common_opposite_probability']:.12f}。"
        f"最弱三拍白化信息由 {reference['worst_sender_three_packet_information']:.9f} "
        f"升至 {best['worst_sender_three_packet_information']:.9f}，"
        f"相对提高 {(best['information_ratio_to_phi90'] - 1) * 100:.3f}%。"
        f"实际最弱两拍奇异值由 {reference['worst_two_packet_margin']:.9f} "
        f"降至 {best['worst_two_packet_margin']:.9f}，"
        f"保留比例为 {100 * best['margin_ratio_to_phi90_worst_sender']:.3f}%。",
        "",
        f"去除上述裕度门槛后，网格最优角度为 {unrestricted['phi_degrees']:.0f}°，"
        f"三拍信息提高 {(unrestricted['information_ratio_to_phi90'] - 1) * 100:.3f}%，"
        f"两拍裕度保留 {100 * unrestricted['margin_ratio_to_phi90_worst_sender']:.3f}%。"
        "这些均为有限网格结果，连续参数域的全局最优性尚未建立。",
        "",
        "| 两拍裕度保留门槛 | 网格所选角度 | 实际保留比例 | 三拍白化信息提高 |",
        "|---:|---:|---:|---:|",
    ]

    pareto = []
    for floor in (0.8, 0.85, 0.9, 0.95, 1.0):
        eligible = [
            row for row in rows
            if row["margin_ratio_to_phi90_worst_sender"] >= floor - 1e-12
        ]
        chosen = max(eligible, key=lambda row: row["worst_sender_three_packet_information"])
        pareto.append({
            "margin_floor_ratio": floor,
            "phi_degrees": chosen["phi_degrees"],
            "p_opposite": chosen["best_common_opposite_probability"],
            "actual_margin_ratio": chosen["margin_ratio_to_phi90_worst_sender"],
            "worst_sender_information": chosen["worst_sender_three_packet_information"],
            "information_ratio_to_phi90": chosen["information_ratio_to_phi90"],
        })
        lines.append(
            f"| {100 * floor:.0f}% | {chosen['phi_degrees']:.0f}° | "
            f"{100 * chosen['margin_ratio_to_phi90_worst_sender']:.3f}% | "
            f"{(chosen['information_ratio_to_phi90'] - 1) * 100:.3f}% |"
        )
    with (HERE / "ANGLE_PARETO.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(pareto[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(pareto)

    lines.extend([
        "",
        "![码本角度与两拍裕度、三拍信息的折中](ANGLE_PARETO.png)",
        "",
        "## 新路径配对开发比较",
        "",
        "六个方向—起点场景各生成 256 条新物理路径，共 1,536 条。"
        "四臂共享物理真值、噪声、原有半幅值输入和基础密钥随机量。"
        "各臂分别用同一批 4,096 条配对健康校准路径确定整路径阈值，"
        "再用另一批 4,096 条配对健康路径评价 FWER。"
        "区间对六格分层，按完整 32 路径批次配对重抽 20,000 次，条件于各自阈值。",
        "",
        "| 设置 | 角度 | 相反转移概率 | 首包累计检出 | 前两包累计检出 | 前三包累计检出 | 健康整路径 FWER |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for arm in summary["schedule_order"]:
        config = summary["codebook_and_schedule_by_arm"][arm]
        rates = summary["cumulative_per_link_detection_by_packet"]["all_six"][arm]
        healthy = summary["healthy_holdout"][arm]
        lines.append(
            f"| {labels[arm]} | {config['phi_degrees']:.0f}° | "
            f"{config['opposite_transition_probability']:.6f} | "
            + " | ".join(percent(rate) for rate in rates)
            + f" | {percent(healthy['fwer'])}（{healthy['hits']}/{healthy['paths']}） |"
        )
    lines.extend([
        "",
        "| 配对比较 | 差值（百分点） | 95% 区间（百分点） |",
        "|---|---:|---:|",
    ])
    contrasts = {
        "schedule_effect_phi90": "B−A，原码本下的调度效应",
        "codebook_effect_uniform_schedule": "均匀禁重复下，80°−90°",
        "codebook_effect_equal_p": "C−B，同一配权下的码本效应",
        "schedule_effect_phi80": "新码本下的调度效应",
    }
    for key, label in contrasts.items():
        value, bounds = pp_interval(summary["three_packet_paired_differences"][key]["all_six"])
        lines.append(f"| {label} | {value} | {bounds} |")
    lines.extend([
        "",
        "| 方向 | A 原码本均匀 | B 原码本配权 | 新码本均匀 | C/D 新码本配权 |",
        "|---|---:|---:|---:|---:|",
    ])
    for angle in ("0deg", "-45deg", "45deg"):
        values = summary["cumulative_per_link_detection_by_packet"][angle]
        lines.append(
            f"| {angle} | "
            + " | ".join(percent(values[arm][2]) for arm in summary["schedule_order"])
            + " |"
        )
    lines.extend([
        "",
        "四臂误报点估计均在 4%–6% 内，最大两臂差小于一个百分点。"
        "固定配权时，80° 码本的三包检出率比 90° 低约 0.391 个百分点。"
        "均匀调度下的码本差值区间跨零。本轮结果支持两个角度下的调度配权收益，"
        "80° 码本的额外检测收益未得到支持。",
        "",
        "三拍信息指标对密钥先取平均，再对等能量预选扰动方向取最弱值。"
        "实际检出率还受逐词非中心参数分布、候选最大化、跨拍相关性和各自阈值影响。"
        "略高的几何指标与较低的扫描命中率在此次设置中同时出现。",
        "",
        "## 独立复核与版本说明",
        "",
        f"独立几何入口从未归一化输出坐标出发，以归档差分白化算子重建 "
        f"{verification['word_matrices_rebuilt']:,} 个三拍信息矩阵。"
        f"它通过二维广义特征方程并交叉调用 scipy.linalg.eigh，复核全部 "
        f"{verification['angles']} 个角度、每角度 "
        f"{verification['policy_grid_points_per_angle']:,} 个概率。"
        f"和运行版对称合同归一化的最大差为 "
        f"{verification['maximum_generalized_minimum_error']:.3g}。",
        "",
        "此前曾发出“角度脚本误用普通特征值”的提醒。定位确认，该写法位于"
        "因熵率单位错误提前终止的临时草稿，未产生角度结果。"
        "产出版本使用对称能量合同变换，现已由另一入口核验。"
        "该提醒撤回，既有 80° 物理开发结果保留。",
        "",
        "这次二次核验只重建矩阵、读取已保存分数和掩码，"
        "未追加或重跑物理开发路径。split42 确认数据和论文工程均未改动。"
        "本轮结果属于探索性开发证据。",
        "",
        "策略文件的非计算性来源文字仍写作 ANGLE_SCREEN.json，实际网格文件为 "
        "ANGLE_GRID.json。为保留运行时输入哈希，策略文件原样留存。"
        "数值对应关系由 ANGLE_GEOMETRY_VERIFY.json 和本报告明确。",
        "",
        "### 复算入口",
        "",
        "在本目录运行以下命令。第三条只读取完成的开发归档。",
        "",
        "~~~powershell",
        "uv run --python 3.11 --with numpy==2.4.6 --with scipy==1.17.1 screen_angle.py",
        "uv run --python 3.11 --with numpy==2.4.6 --with scipy==1.17.1 verify_angle_geometry.py",
        "uv run --python 3.11 --with numpy==2.4.6 --with scipy==1.17.1 verify_angle_development.py development_phi80",
        "uv run --python 3.11 --with matplotlib==3.10.8 --with numpy==2.4.6 make_angle_pareto.py",
        "uv run --python 3.11 build_angle_report.py",
        "~~~",
        "",
        "物理仿真的原命令为",
        "",
        "~~~powershell",
        "uv run --python 3.11 --with numpy==2.4.6 --with scipy==1.17.1 --with mpmath==1.4.1 run_angle_development.py --policy-file ANGLE_POLICIES.json --output development_phi80",
        "~~~",
        "",
        "结果目录存在时运行器拒绝覆盖。原种子重放应写入新的目录并保留重放身份。",
        "",
        f"冻结 W5 提交为 {summary['W5_commit']}。开发流根为 "
        f"{summary['rng_namespace']}，各用途使用独立编号。"
        f"逐路径归档 SHA-256 为 {summary['path_archive_sha256']}。",
        "",
        "[角度网格](ANGLE_GRID.csv) · [独立几何核验](ANGLE_GEOMETRY_VERIFY.json) · "
        "[开发汇总](development_phi80/DEVELOPMENT_SUMMARY.json) · "
        "[逐路径归档](development_phi80/DEVELOPMENT_PATHS.npz)",
    ])
    (HERE / "RESULTS_PHI_ZH.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Rebuilt source-derived RESULTS_PHI_ZH.md and ANGLE_PARETO.csv.")


if __name__ == "__main__":
    main()
