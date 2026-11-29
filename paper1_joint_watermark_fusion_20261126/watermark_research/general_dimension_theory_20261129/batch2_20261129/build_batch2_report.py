"""Generate the second-batch tables and report from checked deterministic data."""
import csv
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent


def load(name):
    return json.loads((HERE/name).read_text(encoding="utf-8"))


def csv_rows(name):
    with (HERE/name).open(encoding="utf-8",newline="") as stream:
        return list(csv.DictReader(stream))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    run=load("RUN.json")
    assert run["status"]=="PASS_BATCH2_DETERMINISTIC_AUDIT"
    assert sha(HERE/"audit_batch2.py")==run["script_sha256"]
    for name,expected in run["outputs_sha256"].items():
        assert sha(HERE/name)==expected,name
    verify=load("VERIFY.json")
    assert verify["status"]=="PASS_SEPARATE_EXACT_CERTIFICATE_VERIFICATION"
    assert verify["RUN_sha256"]==sha(HERE/"RUN.json")
    assert verify["script_sha256"]==sha(HERE/"verify_batch2.py")
    c2=csv_rows("C2_TRANSITION_BOUNDS.csv")
    windows=csv_rows("LONG_WINDOW_BOUNDS.csv")
    graph=load("C3_GRAPH_CERTIFICATE.json")
    covariance=load("COVARIANCE_AUDIT.json")
    claims=[
        ("R1","文本更正与实现核验","用户审阅指出漏加号；本批修正","Sigma00=R，块求和与噪声映射逐项一致","COVARIANCE_AUDIT.json","精确有理及原前端数值核对"),
        ("R2","量词补充","用户审阅；独立第二推导进一步核对D^t S","全输出gamma为精确全空间值，受限方向使用下界","父目录THEORY_BATCH1_ZH.md C1b","长窗受限常数需所有可达子空间或不变性"),
        ("C1c+","用户提出的加强推论，本批独立核证","不重叠报文对联合压缩","偶数L至少gamma，奇数L至少gamma/2","THEORY_BATCH2_ZH.md C1c+","跨拍与过程/量测独立；完整奇偶记录"),
        ("C2a","任务书候选经独立第二推导核证","全部12个转移的三类证明","偶数m且sym(D)>=alpha I时sigma_min>=sqrt(2)alpha","THEORY_BATCH2_ZH.md C2a","二维输出限制解除为任意偶数报文维数"),
        ("C2b","C2a与能量归一化直接推论","白化与谱范数界","两拍总能量常数包含1+||D||^2分母","THEORY_BATCH2_ZH.md C2b","正信号与实际检出排序分别解释"),
        ("C3a","有限图认证命题与实例","B1逐词判据及有限图续接","可达环等价于可无限续接","THEORY_BATCH2_ZH.md C3","对给定模型、字母表、窗口及门槛认证"),
        ("C3b","平稳流认证命题与实例","流平衡、字母边缘与条件熵","有理平稳流给出均匀边缘和具体历史转移","C3_CERTIFIED_STATIONARY_FLOW.csv","未部署或进行新路径性能评价"),
    ]
    with (HERE/"CLAIMS_BATCH2.csv").open("w",encoding="utf-8",newline="") as stream:
        writer=csv.writer(stream,lineterminator="\n")
        writer.writerow(["编号","证据身份","来源或证明","结论","定位","边界"])
        writer.writerows(claims)
    lines=[
        "# 第二批结果",
        "",
        "基准为569887d。本批修正协方差公式、补清受限输入量词，"
        "完成加强C1c与偶数报文构造C2的推导和独立第二审阅，"
        "并把C3落实到有限图与平稳流认证层。",
        "",
        "## 核心结论",
        "",
        "用户提出的不重叠配对推论成立。完全受扰、模型一致型输入、正确完整奇偶白化，"
        "并满足原跨拍及过程／量测独立噪声假设时，禁重复序列的单位报文能量裕量满足",
        "",
        "$$",
        "g_L\\ge\\gamma\\quad(L\\text{偶数}),\\qquad",
        "g_L\\ge\\gamma/2\\quad(L\\ge3\\text{奇数}).",
        "$$",
        "",
        "因此完整活动窗的统一正下界不会随窗口增长衰减。"
        "该加强推论归因于用户本次审阅提出；本批给出第二份推导与矩阵核验。",
        "",
        "C2也成立。报文维数为任意偶数、输出闭合、sym(D)≥αI且α>0时，"
        "取正交反对称J并使用I、J、−I、−J四态均匀禁重复规则，全部12种合法转移满足",
        "",
        "$$",
        "\\sigma_{\\min}(R_bD-DR_a)\\ge\\sqrt2\\,\\alpha.",
        "$$",
        "",
        "相对当前拍输入能量的白化常数为2α²/λmax(V₂)。"
        "相对两拍总报文能量时，应使用2α²/[λmax(V₂)(1+‖D‖₂²)]，"
        "后者才能直接代入加强长窗界。"
        "该构造允许跨平面耦合，sym(D)正定属于充分条件，与离散时间稳定性分别说明。",
        "",
        "完整假设、证明与边界见 [THEORY_BATCH2_ZH.md](THEORY_BATCH2_ZH.md)。"
        "独立审阅的推导、符号检查和实际文件审查见 [PROOF_REVIEW_ZH.md](PROOF_REVIEW_ZH.md)。",
        "",
        "## 协方差及量词更正",
        "",
        "MODEL_ZH.md已补上过程噪声求和与量测噪声项之间的加号，"
        "第一个对角块为R。闭合与非闭合有理模型的逐块公式与独立噪声映射构造完全一致。",
        "",
        f"原四维前端geometry函数也已按实际源码执行检查，窗口3、5、8的最大协方差误差为"
        f"{max(row['maximum_covariance_error'] for row in covariance['frontend_geometry_checks']):.3e}。"
        "第一批差分协方差中的加项正确。此次更正未改变原物理归档。",
        "",
        "C1b已明确全输出空间广义特征值的精确最坏值身份。"
        "受限边输入方向下该值继续作为下界。"
        "若使用更大的受限常数贯穿长窗，必须覆盖每个可达D^t S，或给出S对D不变的条件。",
        "",
        "## 长窗确定性核验",
        "",
        "使用第一批的五维状态、二维输出闭合模型及同一噪声定义。"
        "每个窗口枚举全部禁重复合法词，得到以下读数。",
        "",
        "| 窗口L | 合法词数 | 原粗下界 | 加强下界 | 枚举最小g |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in windows:
        lines.append(
            f"| {row['L']} | {row['enumerated_words']} | "
            f"{float(row['old_gamma_over_L_minus_1']):.9f} | "
            f"{float(row['new_length_independent_bound']):.9f} | "
            f"{float(row['enumerated_minimum_g']):.9f} |")
    lines += [
        "",
        "噪声块对角性由有理矩阵精确验证。枚举数值用于检查实现，"
        "长窗的所有L保证来自不重叠配对证明。",
        "",
        "## 偶数报文构造核验",
        "",
        "采用任务书给出的D=2I+B−Bᵀ，B仅首行末列为1，"
        "J为逐平面四分之一圈。m≥4时D具有跨平面耦合。"
        "每个维数的12种转移都以有理合同分解证明NᵀN−8I半正定。"
        "另给出有理白化能量下界证书，SVD独立检查量级。",
        "",
        "| 报文维数m | 12转移最小SVD | 解析下界 | 精确全方向白化证书 |",
        "|---|---:|---|---|",
    ]
    for m in (2,4,6,8):
        selected=[row for row in c2 if int(row["report_dimension"])==m]
        lines.append(
            f"| {m} | {min(float(row['svd_sigma_min']) for row in selected):.9f} | "
            f"2√2 | 全部12转移通过 |")
    lines += [
        "",
        "下界恰好达到时，双精度末位可略低于2√2；严格边界以有理半正定证书为准。"
        "逐转移常数与矩阵见 [C2_TRANSITION_BOUNDS.csv](C2_TRANSITION_BOUNDS.csv)"
        "和 [C2_EXACT_MATRICES.json](C2_EXACT_MATRICES.json)。",
        "",
        "## C3完成到认证层",
        "",
        "实例为n=4、m=3、非闭合输出，字母表为三个坐标循环置换及其相反数，共六个正交矩阵。"
        "两拍时rank F=4大于奇偶自由度2，无法保证全部有效方向可辨。"
        "三拍时奇偶自由度增为5，按g≥1/100对每个词作精确有理认证。",
        "",
        f"- {graph['all_words']}个三拍词中认证{graph['certified_words']}个，"
        f"最大可续接集合有{graph['viable_history_count']}个两拍历史。",
        f"- 将{len(graph['uniform_six_symbol_cycles'])}个合格六符号周期的平衡流叠加，"
        f"得到{graph['positive_stationary_flow_edges']}条正流边，"
        f"覆盖{verify['stationary_histories']}个正平稳历史，并以P=f/π定义最终历史转移。",
        "- 从所记录的平稳历史分布初始化后，每个字母的单拍边缘精确为1/6。",
        f"- 最终转移的实际条件熵率为{graph['conditional_entropy_bits']:.9f} bit。"
        "若先选定一个周期再永久重复，其全历史条件熵不同，报告未采用该实现。",
        "",
        "这是给定模型、字母表和门槛的可运行转移证书。"
        "尚未接入物理平台，未求通用最优调度，未声称密钥熵率相同或被动窃听安全性。"
        "完整图、矩阵和逐词证书见 [C3_GRAPH_CERTIFICATE.json](C3_GRAPH_CERTIFICATE.json)，"
        "实际概率表见 [C3_CERTIFIED_STATIONARY_FLOW.csv](C3_CERTIFIED_STATIONARY_FLOW.csv)。",
        "",
        "## 证据身份与后续",
        "",
        "本批新增物理路径数、阈值校准数均为0。"
        "独立第二推导由只读协作助手完成，属于研究内部证明审查。"
        "各命题与实例身份见 [CLAIMS_BATCH2.csv](CLAIMS_BATCH2.csv)。"
        "第三批D、E继续处理任意实际模板秩的扫描器概率命题和二维／四维实际评分核验。",
        "",
        f"另外一条不导入主审计脚本的计算路径，用特征多项式法核对"
        f"{verify['C2_ordered_transitions_checked']}个C2转移的精确半正定证书，"
        f"并用全部主子式法重新判定C3的{verify['C3_words_checked_by_all_principal_minors']}个窗口词。"
        "平稳流、边缘分布及条件熵也重新核对，结果见 [VERIFY.json](VERIFY.json)。",
        "",
        "## 复算",
        "",
        f"环境为Python {run['python']}、NumPy {run['numpy']}、SciPy {run['scipy']}、"
        f"SymPy {run['sympy']}。运行只读第一批精确模型和现有前端代码。",
        "",
        "~~~powershell",
        "$env:PYTHONUTF8 = '1'",
        "$env:PYTHONDONTWRITEBYTECODE = '1'",
        "$env:OPENBLAS_NUM_THREADS = '1'",
        "# 在本目录执行",
        f"uv run --with numpy=={run['numpy']} --with scipy=={run['scipy']} --with sympy=={run['sympy']} python -B audit_batch2.py",
        f"uv run --with sympy=={run['sympy']} python -B verify_batch2.py",
        "uv run python -B build_batch2_report.py",
        "~~~",
        "",
        "运行元数据和各机器输出哈希记录于 [RUN.json](RUN.json)。",
        "",
    ]
    (HERE/"RESULTS_ZH.md").write_text("\n".join(lines),encoding="utf-8",newline="\n")
    manifest={
        "baseline_commit":run["baseline_commit"],
        "evidence":"Deterministic mathematics, internal independent second derivation, exact certificate checks.",
        "files":{path.name:sha(path) for path in sorted(HERE.iterdir())
                 if path.is_file() and path.name!="DELIVERY_MANIFEST.json"},
        "revised_first_batch_documents":{
            name:sha(HERE.parent/name) for name in ("MODEL_ZH.md","THEORY_BATCH1_ZH.md")},
    }
    (HERE/"DELIVERY_MANIFEST.json").write_text(
        json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8",newline="\n")
    print(HERE/"RESULTS_ZH.md")


if __name__=="__main__":
    main()
