"""Generate the D/E summary from frozen, hashed replay tables."""
import csv
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
JOINT=HERE.parents[2]
FIRST3=JOINT/"watermark_research/first3_receiver_theory_20261129"


def load(name):
    return json.loads((HERE/name).read_text(encoding="utf-8"))


def rows(name):
    with (HERE/name).open(encoding="utf-8",newline="") as stream:
        return list(csv.DictReader(stream))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    run=load("D_E_RUN.json")
    verify=load("D_E_VERIFY.json")
    if run["status"]!="PASS_D_E_EXISTING_DATA_REPLAY":
        raise ValueError(run["status"])
    if verify["status"]!="PASS_INDEPENDENT_D_E_READOUT":
        raise ValueError(verify["status"])
    for name,expected in run["output_sha256"].items():
        if sha(HERE/name)!=expected:
            raise AssertionError((name,"source replay hash"))
    early=rows("E2_4D_EARLY3_BOUNDS.csv")
    windows=rows("E2_4D_WINDOW_SUMMARY.csv")
    score=rows("E2_4D_SCORE_REPLAY.csv")
    empirical=rows("E2_4D_EARLY3_EMPIRICAL.csv")
    first3_run=json.loads((FIRST3/"RUN.json").read_text(encoding="utf-8"))
    first3=load("E1_W5_VERIFY.json")
    statuses={}
    for row in windows:
        statuses[row["signal_status"]]=statuses.get(row["signal_status"],0)+1
    min_keyavg=min(float(row["exact_key_average_early3_lower"]) for row in early)
    max_keyavg=max(float(row["exact_key_average_early3_lower"]) for row in early)
    min_worst=min(float(row["exact_key_worst_early3_lower"]) for row in early)
    min_observed=min(float(row["archived_target_empirical_early3_rate"]) for row in early)
    max_observed=max(float(row["archived_target_empirical_early3_rate"]) for row in early)
    mean_observed=sum(float(row["archived_target_empirical_early3_rate"]) for row in early)/len(early)
    empirical_ci=[json.loads(row["clopper_pearson_95"]) for row in empirical]
    empirical_lower=min(interval[0] for interval in empirical_ci)
    empirical_upper=max(interval[1] for interval in empirical_ci)
    primary=next(row for row in early if row["configuration"]=="U_unstable_R35x2"
                 and row["input"]=="burst")
    primary_persistent=next(row for row in windows
                            if row["configuration"]=="U_unstable_R35x2"
                            and row["input"]=="burst" and row["decision_time"]=="58")
    primary_shutdown={t:next(row for row in windows
                             if row["configuration"]=="U_unstable_R35x2"
                             and row["input"]=="burst" and row["decision_time"]==str(t))
                      for t in (110,111,112)}
    focus_names=("U_unstable_R35x2","R_stable_R35x2")
    focus_times=("50","51","52","58","80","109","110","111","112","113","117")
    lines=[
        "# 第三批结果：一般模板概率界与二维／四维接收器回归",
        "",
        "本批从第二批599496e的C1c+、C2及C3认证结果出发，完成D一般扫描概率命题、E1二维W5回归和E2四维接收器回放。只读既有冻结阈值和物理归档，没有生成随机数、物理路径或新阈值。",
        "",
        "## D：实际扫描器的概率界",
        "",
        "冻结扫描器对当前窗口内实际模板的投影分数取最大。条件于预选输入、合法密钥和冻结阈值，秩为r的模板投影服从自由度r、非中心参数λ=||Pμ||²的非中心卡方分布。扫描分数不低于任何一个候选分数，因此其报警概率下界为各候选尾概率的最大值。多窗口结论使用事件包含关系，不假设重叠窗口独立。",
        "",
        "该命题覆盖真实起点仍在窗内的早检，也覆盖起点离窗后的持续受扰。若输入演化失配但噪声白化不变，将实际投影均值P(μ+d)代入即可。窗口内没有有效输入时不产生正信号保证。由于重叠会截断噪声分布，本命题不条件于此前未报警。[完整D定理](PROBABILITY_THEOREM_D_ZH.md)",
        "",
        "## E1：二维W5 split40数值复现",
        "",
        "| split40不稳定六格等权读数 | 重算值 | 任务书目标 |",
        "|---|---:|---:|",
        f"| 对每格取最坏禁重复三态片段的期望早检下界 | {first3['worst_key_six_cell_equal_weight_percent']:.9f}% | 99.991890% |",
        f"| 按均匀禁重复密钥平均的期望早检下界 | {first3['uniform_key_six_cell_equal_weight_percent']:.9f}% | 99.998784% |",
        f"| 登记方向和发送端最差逐边下界 | {first3['registered_set_worst_edge_percent']:.9f}% | 99.893860% |",
        f"| split40路径表的前三份报文逐边经验率 | {100*first3['observed_path_level_mean_early_rate']:.6f}% | 原归档 |",
        "",
        f"最坏项是在每格的36种合法连续三拍旋转片段中取最小概率下界，再作六格等权汇总；它不是对整条150拍密钥路径取最坏。密钥平均项则对36种三拍片段等概率求平均。三项对目标值的最大舍入差为{max(first3['absolute_error_percentage_points']):.2e}个百分点。使用split40的冻结阈值{first3['threshold']:.12f}，split40有六个不稳定场景、每场景608条原确认路径，未添加样本。",
        "",
        "split40路径记录保存逐边早检掩码而没有逐拍分数。因此本次对E1的经验率由原掩码复算，"
        "实际C内核分数的直接矩阵回归沿用第一批已归档的split16回放证书。"
        f"首批W5确定性回归逐拍复算{first3_run['direct_scores_replayed']}个前三拍分数，"
        f"最大绝对差为{first3_run['maximum_errors']['direct_score_absolute_error']:.3e}。"
        "split40本轮直接复算冻结路径掩码及阈值，未重新采样接收器阈值。",
        "",
        "## E2：四维状态、二维报文实际窗口",
        "",
        f"本次使用Task4 namespace85的12种量测质量配置，每个配置的连续和六开四关输入各512条既有物理路径，共{12*2*512:,}条已确认路径。48个原始NPZ逐文件SHA-256全部通过，合计{run['data_identities']['Task4_total_bytes']:,}字节。新前端阈值直接从健康校准RUN读取，未再次校准。",
        "",
        f"84条模型—链路记录显示 H 为满行秩二维输出，八报文观测矩阵 rank(O)=2，奇偶白化秩为14。最大闭合相对误差为{verify['max_output_closure_relative_error']:.3e}。窗口真实输入为零时不报告正信号保证。",
        "",
        f"四维接收器分数回放覆盖24个配置×输入归档单元，每单元抽取前4个既有path_id，跨150拍和七条边与NPZ保存的实际 no-repeat 前端分数比较。最大绝对误差为{verify['compiled_vs_archived_max_abs_error']:.3e}。再用独立SVD最小二乘重算抽样窗口，最大差为{verify['direct_SVD_vs_compiled_max_abs_error']:.3e}。",
        "",
        "所有512个既有key路径均逐窗计算实际投影秩和非中心参数。独立枚举禁重复有限密钥后，前三报文下界的key平均范围为"
        f"**{100*min_keyavg:.4f}%–{100*max_keyavg:.4f}%**，"
        f"全配置中取最坏合法三拍key片段后的最小下界为{100*min_worst:.4f}%，有些高信号上界在双精度中舍入为100%，不表示严格必检。"
        f"namespace85既有路径的目标边前三拍经验率范围为{100*min_observed:.3f}%–{100*max_observed:.3f}%，单元平均{100*mean_observed:.3f}%。"
        f"24个配置×输入格各有512条路径，路径级前三拍精确二项95%区间的总体外包范围为{100*empirical_lower:.2f}%–{100*empirical_upper:.2f}%。"
        "每个窗口的rank、投影能量、尾概率、实际报警率和模板有效性见 [E2逐窗表](E2_4D_WINDOW_SUMMARY.csv)。",
        "目标边早检的逐格事件数与Clopper–Pearson区间见 [E2早检区间表](E2_4D_EARLY3_EMPIRICAL.csv)。区间条件于已确认namespace85归档，不代表独立新确认。",
        f"408个重点决策窗口中，真实活动均值被某扫描模板精确包含的有{statuses.get('exact_scanned_template',0)}个，停扰后的模板投影失配窗口有{statuses.get('projected_template_mismatch',0)}个，整窗实际输入为零的有{statuses.get('no_effective_input',0)}个。早检经验率是有限namespace85路径统计，可能低于其概率期望下界，逐格区间可用于显示有限样本精度。",
        "",
        "| 主格 U、不稳定、R35×2 | 三报文界／实际读数 |",
        "|---|---:|",
        f"| 连续和burst的前三报文精确key平均界 | {100*float(primary['exact_key_average_early3_lower']):.5f}% |",
        f"| 同三报文最坏合法三态片段界 | {100*float(primary['exact_key_worst_early3_lower']):.5f}% |",
        f"| 连续输入实际早检率 | {100*float(next(r['archived_target_empirical_early3_rate'] for r in early if r['configuration']==primary['configuration'] and r['input']=='continuous')):.3f}% |",
        f"| burst输入实际早检率 | {100*float(primary['archived_target_empirical_early3_rate']):.3f}% |",
        "",
        "主格burst每拍输入幅值为6。第一、第二、第三份受扰报文到达时，均值模板rank为2，key平均概率下界依次为"
        +", ".join(f"{100*float(primary[k]):.3f}%" for k in (
            "report1_key_average_lower","report2_key_average_lower","report3_key_average_lower"))
        +"。第三份报文时窗口仍含五份健康报文。burst在t=58已越过真实起点，当前拍处于四拍关闭段，但窗口仍保留此前活动报文；该窗投影下界为"
        +f"{100*float(primary_persistent['exact_no_repeat_key_average_lower']):.3f}%"
        +"。窗口起点已移出真实攻击起点时，扫描使用窗口偏移0的真实活动模板。",
        "",
        r"突发burst在t=110、111、112处仍有先前攻击报文留在窗口，但有限攻击已经停止。周期活动模板对实际均值存在截断失配，报告使用冻结模板投影计算概率界，并明确标为模板失配。主格的key平均投影界依次为"
        +", ".join(f"{100*float(primary_shutdown[t]['exact_no_repeat_key_average_lower']):.3f}%"
                   for t in (110,111,112))
        +"。t=113起八拍窗口已没有burst输入，判为无有效输入，不报告攻击信号下界。连续输入在t=110至116仍有部分活动报文留在窗口，t=117起全窗无输入。",
        "",
        "这说明D的概率公式能按真实模板秩和阈值落到接收器。它同时显示停扰跨界窗口需要使用实际截断均值，而关闭后的空窗只剩健康误报问题。输出模板投影下界不代表MSE或融合收益。",
        "",
        "## 证据身份",
        "",
        "W5理论和split40结果均为既有记录重算。四维路径来自之前已完成的Task4 namespace85确认，本批是相同归档上的新接收器理论接线与评分回放，不是独立确认，不宣称新增样本。没有新阈值或新物理仿真。所有来源、归档摘要、代码和逐路径/逐窗机器读数保存在本目录。",
        "",
        "## 复算",
        "",
        f"环境为Python {run['python']}、NumPy {run['numpy']}、SciPy {run['scipy']}。48个NPZ默认从{run['data_identities']['Task4_archives_root']}读取，可通过环境变量TASK4_ARCHIVE_ROOT切换目录。",
        "",
        "~~~powershell",
        "$env:PYTHONUTF8='1'",
        "$env:PYTHONDONTWRITEBYTECODE='1'",
        "$env:OPENBLAS_NUM_THREADS='1'",
        "uv run --with numpy==2.5.5 --with scipy==1.18.1 python -B audit_d_e.py",
        "uv run --with numpy==2.5.5 --with scipy==1.18.1 python -B verify_d_e.py",
        "uv run python -B build_d_e_report.py",
        "~~~",
        "",
        "复算不需要D1/D2训练目录，也不会生成随机数。",
        "",
    ]
    (HERE/"RESULTS_D_E_ZH.md").write_text("\n".join(lines),encoding="utf-8",newline="\n")
    manifest={
        "baseline_commit":run["baseline_commit"],
        "data_use":run["data_use"],
        "files":{path.name:sha(path) for path in sorted(HERE.iterdir())
                 if path.is_file() and path.name!="DELIVERY_MANIFEST.json"},
    }
    (HERE/"DELIVERY_MANIFEST.json").write_text(
        json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8",newline="\n")
    print(HERE/"RESULTS_D_E_ZH.md")


if __name__=="__main__":
    main()
