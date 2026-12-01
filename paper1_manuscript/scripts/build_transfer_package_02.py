import csv
import hashlib
import json
import re
import subprocess
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
REPO = PROJECT.parent
W5 = Path(r"D:\paperlast-w5-frozen-b5d2bb9")
LOCK = REPO / "paper1_joint_watermark_fusion_20261126/watermark_research/half_amplitude_confirm_20261130/HALF_AMPLITUDE_LOCK_SPLIT42.json"
CONFIRM = LOCK.parent / "confirm_split42"
BT = chr(96)
DOCS = [
    ("W5 半幅值最终结果", "31bf5e317fd23bb1b7184cb409149dd32c36ee51",
     "paper1_joint_watermark_fusion_20261126/watermark_research/half_amplitude_confirm_20261130/confirm_split42/HALF_AMPLITUDE_FINAL_RESULTS_ZH.md"),
    ("Baldoni W5 本地适配确认", "5004167343d7da884d2bb60363cd35bb7819d0d6",
     "paper1_joint_watermark_fusion_20261126/watermark_research/BALDONI_W5_CONFIRM_RESULTS_V10_ZH.md"),
    ("融合表 T 与 common-G 归因", "5004167343d7da884d2bb60363cd35bb7819d0d6",
     "paper1_joint_watermark_fusion_20261126/FUSION_ATTRIBUTION_ZH.md"),
    ("核心文献差异", "5004167343d7da884d2bb60363cd35bb7819d0d6",
     "paper1_joint_watermark_fusion_20261126/watermark_research/half_amplitude_confirm_20261130/literature/LITERATURE_DIFFERENCES_ZH.md"),
]


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def main():
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    if lock["seed_namespace_root"] != [20261130, 883701, 42]:
        raise ValueError("Not the frozen split42 lock")
    log = (PROJECT / "main.log").read_text(encoding="utf-8", errors="replace")
    pages = re.findall(r"Output written on main\.pdf \((\d+) pages?", log)
    if not pages:
        raise ValueError("No successful page count in main.log")
    over = [float(x) for x in re.findall(r"Overfull \\hbox \(([-0-9.]+)pt too wide\)", log)]
    errors = [x for x in log.splitlines() if "! LaTeX Error:" in x]
    undefined = [x for x in log.splitlines() if "undefined" in x.lower() and
                 ("reference" in x.lower() or "citation" in x.lower())]
    aux_text = (PROJECT / "main.aux").read_text(encoding="utf-8", errors="replace")
    bibliography_status = (
        "- main.pdf 已包含 BibTeX 生成的参考文献表。"
        if (PROJECT / "main.bbl").is_file() and "\\citation" in aux_text
        else "- 当前主稿尚未生成参考文献表，请在补入引用后重新运行 build.ps1。"
    )
    tikz = subprocess.check_output(
        [r"D:\Applications\MiKTeX\miktex\bin\x64\kpsewhich.exe", "tikz.sty"],
        text=True, encoding="utf-8").strip()

    lines = [
        "# 第 2 批回传资料包", "",
        "生成日期：2026-12-01。投稿模板参考此前稿件的 Elsevier elsarticle 体系，当前采用 final 5p 双栏模式。",
        "行文与实验叙述参考稿为《An Exact Pre-Alarm Safety--Accuracy Boundary for Constant-Radius State Saturation》，文件 `D:\\wenxian\\paper1\\paperlast_working_copy\\JFI_paper_pre_submission_audit\\manuscript\\manuscript.tex`，其关键词包含 multiplicative watermarking。借鉴其 Elsevier frontmatter、模型和理论先于数值验证、实验先列评价协议再报告冻结点估计与数值来源、最后限定适用范围的组织方式。当前论文的技术内容与分节仍按本稿冻结结构，英文正文只使用主笔定稿。",
        "", "## 1. 编译与绘图依赖", "",
        f"- build.ps1 编译成功，main.pdf 共 {pages[-1]} 页。",
        f"- LaTeX Error：{len(errors)}。未定义引用警告：{len(undefined)}。",
        f"- Overfull hbox 共 {len(over)} 个，最大宽度 {max(over, default=0):.3f} pt，超过10 pt者 {sum(x > 10 for x in over)} 个。",
        f"- TikZ 已安装：kpsewhich tikz.sty 返回 {tikz}。",
        bibliography_status,
        "- ji2026projection 内部 equation-by-equation comparison note 已从 refs.bib 删除。未使用的 subcaption 已移除。",
        "", "## 2. 自动生成 LaTeX 表格原文", ""
    ]
    for name in ["primary_results.tex", "directional_detection.tex",
                 "health_fwer.tex", "baldoni_adaptation.tex",
                 "estimation_and_tail.tex"]:
        text = (PROJECT / "tables" / name).read_text(encoding="utf-8").rstrip()
        lines += ["### tables/" + name, "", BT * 3 + "latex", text, BT * 3, ""]

    exp = (PROJECT / "sections/05_experiments.tex").read_text(encoding="utf-8").rstrip()
    lines += ["### sections/05_experiments.tex", "",
              BT * 3 + "latex", exp, BT * 3, "",
              "引用图文件：figures/cumulative_detection_by_direction.pdf 与 figures/attack_mse_tail_ccdf.pdf；对应 PNG 预览位于同一目录。第 2 节与第 3 节的系统架构图和转移拓扑图由 figures/link_architecture.tex 与 figures/transition_support.tex 绘制。攻击窗 MSE CCDF 数据由 split42 逐路径 MSE 生成。"]

    config_rel = "paper1_original50_source_20261121/configuration_snapshot.json"
    run_rel = "paper1_watermark_early_detection_20261125/comparators/transfer_validation/confirm/RUN.json"
    cfg_path = W5 / config_rel
    run_path = W5 / run_rel
    if sha(cfg_path) != lock["W5_source_hashes"][config_rel]["sha256"]:
        raise ValueError("W5 configuration hash mismatch")
    if sha(run_path) != lock["W5_source_hashes"][run_rel]["sha256"]:
        raise ValueError("split22 RUN hash mismatch")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    run = json.loads(run_path.read_text(encoding="utf-8"))
    graph = cfg["graph"]
    degree = [sum(row) for row in graph["adjacency"]]
    links = cfg["attack_links"]
    link_pairs = ", ".join(
        "(" + str(link["receiver"]) + "," + str(link["sender"]) + ")"
        for link in links
    )

    lines += ["", "## 3. W5 模型参数、图拓扑和受扰边", "",
        f"- 50个节点，二维状态、二维报文，时域150拍。"
        f"不稳定矩阵 A_U={json.dumps(cfg['A_unstable'])}；稳定矩阵 A_S={json.dumps(cfg['A_stable'])}；Q={json.dumps(cfg['Q'])}；所有节点 R_j=0.5 I_2。",
        "- 全部节点量测矩阵 H_j 均为对角阵，以下列出50个节点的完整对角元。受扰发送端以 Yes 标记。",
        "", "| Node j (zero-based) | h1 | h2 | Disturbed sender |",
        "|---:|---:|---:|:---:|"]
    attacked_senders = {int(x["sender"]) for x in links}
    for j, h in enumerate(cfg["H"]):
        if h[0][1] != 0 or h[1][0] != 0:
            raise ValueError(f"H[{j}] is not diagonal")
        lines.append(f"| {j} | {h[0][0]:.16g} | {h[1][1]:.16g} | "
                     f"{'Yes' if j in attacked_senders else ''} |")
    lines += ["", "受扰链路映射如下。", "",
        "| 有向物理链路 | Receiver 零/一基 | Sender 零/一基 | h1 | h2 |",
        "|---|---:|---:|---:|---:|"]
    for x in links:
        j = int(x["sender"])
        lines.append(f"| {x['physical']} | {x['receiver']}/{int(x['receiver'])+1} | "
                     f"{j}/{j+1} | {cfg['H'][j][0][0]:.16g} | {cfg['H'][j][1][1]:.16g} |")
    symmetric = all(graph["adjacency"][i][j] == graph["adjacency"][j][i]
                    for i in range(50) for j in range(50))
    lines += ["", f"- 几何图 seed={graph['seed_selected']}，半径={graph['radius']}，"
              f"connected={graph['connected']}，配置边数={graph['edge_count']}，"
              f"节点度范围=[{min(degree)},{max(degree)}]，邻接矩阵对称={symmetric}。",
              f"- 六条受扰链路按冻结次序为 {', '.join(x['physical'] for x in links)}；"
              f"零起算 receiver-sender pairs 为 {link_pairs}。",
              "- 攻击为[t=50,t=110)，三个方向0°、−45°、+45°，两个起点50、65，共六格。输入按原协议归一后乘0.5，故位移范数比0.5、平方能量比0.25。",
              "- configuration_snapshot 标记为从哈希固定历史源重新生成，不是原始 logged-run snapshot。配置SHA-256 "
              + lock["W5_source_hashes"][config_rel]["sha256"] + "。"]

    unstable = run["thresholds"]["unstable"]
    lines += ["", "## 4. split22 冻结阈值机制", "",
        f"- split22 namespace={run['identity']['namespace']}；每模型校准路径{run['identity']['calibration_per_model']}，健康留出{run['identity']['health_holdout_per_model']}。"
        f"整路径FWER目标={unstable['no_repeat_exact']['target_fwer']:.2%}，顺序统计量rank={unstable['no_repeat_exact']['one_based_rank']}（1-based）。",
        "- 校准事件为健康整路径在决策拍5–149、六条监测边任一报警。每种exact匹配编码臂、每种动力学分别固定阈值，报警条件严格为score > threshold。split42不重新估阈值。",
        "", "| Dynamics | Arm | Exact threshold | Calibration paths | Rank | Target FWER |",
        "|---|---|---:|---:|---:|---:|"]
    for model in ["unstable", "stable"]:
        for arm in ["no_repeat", "iid", "no_opposite"]:
            rec = run["thresholds"][model][arm + "_exact"]
            lines.append(f"| {model} | {arm} | {rec['threshold']:.15g} | "
                         f"{rec['paths']} | {rec['one_based_rank']} | {rec['target_fwer']:.2f} |")

    lines += ["", "## 5. split42 分析分母", "",
        f"- 唯一确认性比较A−B。namespace根={lock['seed_namespace_root']}。"
        f"每格{lock['sample_size_per_scene']:,}条攻击路径，"
        f"{lock['independent_batches_per_scene']}个32路径批次。"
        f"健康留出每动力学{lock['health_holdout_paths_per_model']:,}条。",
        "- 路径内先平均六条受扰边前三报文命中指示，再六格等权汇总。主区间为六格内整批配对bootstrap，"
        f"{lock['analysis']['bootstrap_replicates']:,}次，条件于split22阈值。",
        "- C禁相反为描述性次要比较。逐路径表76,032行。结果生成锁SHA-256 "
        + sha(LOCK) + "。"]

    lines += ["", "## 6. 冻结结果文档原文", ""]
    for title, commit, rel in DOCS:
        text = subprocess.check_output(["git", "show", f"{commit}:{rel}"],
                                       cwd=REPO, text=True, encoding="utf-8")
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        lines += ["### " + title, "",
                  f"提交={commit}；路径={rel}；文本SHA-256={digest}。",
                  "", BT * 4 + "markdown", text.rstrip(), BT * 4, ""]

    target = PROJECT / "TRANSFER_PACKAGE_02_ZH.md"
    target.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"status": "PASS_transfer_package_generated",
                      "output": str(target), "bytes": target.stat().st_size,
                      "lines": len(lines), "source_docs": len(DOCS),
                      "namespace": lock["seed_namespace_root"]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
