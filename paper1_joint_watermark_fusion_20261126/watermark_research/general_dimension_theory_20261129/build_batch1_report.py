"""Build scope, claim identities and the first-batch report from checked outputs."""
import csv
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
CLAIMS = [
    ("O-A","已有原命题","S1 §2 命题A","ker Z = im O；Gaussian奇偶记录的均值变化判据","A1","标准零空间结论；保留原文待审身份"),
    ("O-B","已有原命题","S1 §2 命题B","有限事件时间嵌入、支持约束、有效报文与输出偏移区分","MODEL、A2、B4","原稿明确有限边界，未给通用报警或闭环损失"),
    ("O-K","已有原命题","S1 §1、4、6","预选输入、密钥独立、此前未报警条件化限制","MODEL","保留原概率信息条件"),
    ("O-2D","已有原命题","S2 两拍转移与严格正信号","二维四态12种转移行列式与两拍广义能量常数","C1b","原命题针对n=m=2和可逆H"),
    ("O-H","已有原命题","S3 禁重复熵与禁相反规则","均匀边缘、均匀三择、条件熵与等依赖对照","C1原调度","沿用已有命题，独立于本批状态维数"),
    ("O-3","已有原命题","S4 §2–5","前三报文真实起点、投影秩、正确白化与概率下界","后续D的输入","本批仅核读与记录"),
    ("A1","从原命题直接推出","O-A","非退化完整奇偶白化保持零空间；冗余支撑压缩的信息二次型","THEORY A1","若噪声退化或删减非冗余方向，改用实际W"),
    ("A2","从原命题直接推出","O-B及可逆／正交解码","窗口有效商空间、参数等价和报文能量守恒","THEORY A2","与全事件商空间分开"),
    ("B1","新命题待独立审查","O-A及有限维Rayleigh商工具","g的特征值公式、交集与秩拼接等价、必要维数条件","THEORY B1","新整理的防御判据；标准工具本身不列为创新"),
    ("B2","从原命题直接推出","B1及有限集合最小值","全允许序列统一正界与集合缩小的弱单调性","THEORY B2","依赖B1审查；在线可续接归后续C3"),
    ("B3","新命题待独立审查","O-B与S4可逆H启动特例","rank O_h = rank O_L时健康前缀保证所有有效输入可辨","THEORY B3","局部不可见状态仍可存在"),
    ("B4","从原命题直接推出","O-B、B1、B3核论证","完整／启动／停止各用真实嵌入；健康尾部同秩充分条件","THEORY B4","奇异A停止反例保留"),
    ("C1a","新命题待独立审查","闭合输出的标准不变子空间性质","满行秩H下HA=DH等价于ker H的A不变性，D唯一","THEORY C1a","任意n，二维输出，H†仅作右逆"),
    ("C1b","从原命题直接推出","O-2D与C1a","任意n的闭合二维输出禁重复两拍正裕量","THEORY C1b","保留det D>0、tr D>0为充分条件"),
    ("C1c","从原命题直接推出","S2线性压缩能量与C1b","完整受扰L窗g >= gamma/(L-1)","THEORY C1c","固定有限L、每对均受扰且输入模型一致"),
    ("N-W5","数值实例","G2、G2R","12个冻结发送端模型、144种转移两拍常数回归","W5_PAIR_REGRESSION.csv","双精度；正性依赖原代数证明"),
    ("N-n5","数值实例","本批固定有理矩阵","n=5,m=2、隐藏维数3、奇异A的闭合实例及108个四拍合法词","EXACT_WITNESSES与C1_FULL_WINDOW_CHECK","有理秩和符号等式精确；能量常数为双精度"),
    ("N-4D","数值实例","S5、S5I、S5A","四维平台既有闭合残差和恒定／突发模板身份","FOUR_DIMENSIONAL_SCOPE_READOUT.json","本批仅读取原归档；实际评分回归属于E"),
]
SCOPE = [
    ("一般有限窗口","任意n、m_j、L；固定线性T","完整奇偶空间且残差噪声正定","B1的秩、交集与能量公式","无有效报文／零残差自由度单列","第一批完成"),
    ("局部不可观测","rank O_L可小于n","以实际有效报文为分母","A1、A2、B1–B4","无全状态范数保证","第一批完成"),
    ("启动边界","前h份有效报文健康","rank O_h=rank O_L","所有非零窗口位移可辨","量化改进另算g；秩失败不自动推出不可辨","第一批完成"),
    ("停止边界","末尾h份有效报文健康","尾部观测行块秩等于rank O_L","所有非零窗口位移可辨","一般奇异A下尾部条件可能失败","第一批完成"),
    ("任意n的二维闭合输出","m_j=2、rank H=2、HA=DH","det D>0、tr D>0、V2正定、动态输入活动相邻对","C1b全部12转移正裕量；C1c完整长窗界","一般非闭合H不覆盖；常量／突发另用实际T","第一批完成"),
    ("奇异残差噪声或删减支撑","按实际W_act建模","直接检查im F与ker W_act","实际W的Rayleigh公式仍适用","不能自动以im O替代ker W_act","边界已交付"),
    ("异构报文维数","逐边m_j可不同","每边时标、模型与噪声正确","A、B逐边适用","现有common-G需同维创新，异构融合接口另定","边界已交付"),
    ("现有四维平台","n=4,m_j=2，原常量／六开四关输入","读取既有接口与闭合审计","A、B可按实际模板T使用","C1动态输入公式不直接替代原族；实际评分回归未执行","第三批E待做"),
    ("偶数高维报文构造","任务书C2候选系统类","尚需独立核证全部转移与下界","本批未给出定理验收","按第二批交付","待做"),
    ("一般非闭合／奇数维调度","给定模型、字母表与长窗","先用B1判断每个窗口","本批给窗口判据","可无限续接、边缘分布与条件熵归C3","待做"),
    ("一般实际扫描概率","任意实际模板秩","正确白化、真模板覆盖、条件高斯","沿用S4作为后续依据","本批不生成新一般概率表","第三批D待做"),
]


def load(name):
    return json.loads((HERE/name).read_text(encoding="utf-8"))


def read_csv(name):
    with (HERE/name).open(encoding="utf-8",newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(name, header, values):
    with (HERE/name).open("w",encoding="utf-8",newline="") as stream:
        writer=csv.writer(stream,lineterminator="\n")
        writer.writerow(header)
        writer.writerows(values)


def main():
    run=load("RUN.json")
    assert run["status"]=="PASS_BATCH1_DETERMINISTIC_CHECKS"
    assert hashlib.sha256((HERE/"audit_batch1.py").read_bytes()).hexdigest()==run["script_sha256"]
    for name,expected in run["deterministic_outputs_sha256"].items():
        assert hashlib.sha256((HERE/name).read_bytes()).hexdigest()==expected,name
    write_csv("CLAIMS.csv",["编号","证据身份","原命题与来源","内容","新定位","采用限制"],CLAIMS)
    write_csv("SCOPE.csv",["对象","维数与输入","必要核对","可使用结论","边界","阶段"],SCOPE)
    pairs=read_csv("W5_PAIR_REGRESSION.csv")
    exact=load("EXACT_WITNESSES.json")
    window=load("C1_FULL_WINDOW_CHECK.json")
    four=load("FOUR_DIMENSIONAL_SCOPE_READOUT.json")
    lines=[
        "# 一般维数研究第一批结果",
        "",
        "基准为3446174。本批交付A、B、C1，包含一般模型、有效输入与量词、窗口判据、"
        "任意状态维数下的二维闭合输出推论，以及确定性核验。",
        "",
        "**状态维数限制已解除到任意n。** A、B允许任意报文维数和局部不可观测。"
        "C1保留二维报文与输出闭合条件HA=DH，把原先可逆2×2的H推广为任意n下的满行秩2×n矩阵。"
        "输出闭合等价于ker H对A不变，D=HAH†唯一。全状态矩阵A可以奇异，隐藏模态可以存在。",
        "",
        "新整理的B1、B3、C1a保留“新命题待独立审查”身份。12种转移的符号核验和精确实例支持推导检查，"
        "独立证明审查按第二批安排。来源对照见 [CLAIMS.csv](CLAIMS.csv)。",
        "",
        "## 数学交付",
        "",
        "| 新编号 | 假设与结论摘要 |",
        "|---|---|",
        "| A1 | 完整左零空间、残差噪声在该空间正定时，ker W=im O；秩为Lm_j−rank O。 |",
        "| A2 | 同一窗口报文相同的参数归为同一有效输入；正交编码保持报文能量。 |",
        "| B1 | g=λ_min(UᵀWᵀWU)；g>0等价于有效报文空间与健康轨迹空间零交集，也等价于拼接秩可加。 |",
        "| B2 | 非空有限合法集合全部正裕量才得到统一正界；缩小集合无条件保证最坏裕量不下降。 |",
        "| B3 | 前h份健康且rank O_h=rank O_L时，每个有效启动位移可辨，允许局部不可观测。 |",
        "| B4 | 完整、启动、停止各按实际时间嵌入分析；健康尾部可使用相应行块的同秩条件。 |",
        "| C1a | 满行秩二维输出闭合等价于ker H对A不变，D=HAH†唯一。 |",
        "| C1b | det D>0、tr D>0、V₂正定及模型一致型活动相邻对下，12种禁重复转移均有严格正能量界。 |",
        "| C1c | 完整受扰L窗、全部相邻态不同且L≥2时，g_L≥γ/(L−1)>0。 |",
        "",
        "一般模型和权限、能量、支持、时标见 [MODEL_ZH.md](MODEL_ZH.md)。"
        "每条命题的假设、结论、证明和边界见 [THEORY_BATCH1_ZH.md](THEORY_BATCH1_ZH.md)。",
        "",
        "## 确定性核验",
        "",
        f"- 一般2×2符号矩阵逐项验证全部{run['symbolic_ordered_transition_identities']}种不同态转移，"
        "三类行列式公式的符号差均为零。",
        f"- {run['exact_boundary_examples']}个有理矩阵窗口覆盖无奇偶自由度、参数秩亏、"
        "局部不可观测、前缀条件成立／失败、非闭合输出、停止边界、空有效输入和必要维数条件不足。",
        "- 五维状态实例的H为2×5，局部不可见子空间为3维，A奇异，"
        "精确验证HA=DH及rank O₈=2。禁重复相邻对满足B1，iid重复I序列与健康轨迹空间相交。",
        "- 奇异残差协方差、接收器删减支撑和近奇异转移另有精确见证。"
        "近奇异例在有理算术下秩为2，而相对1e−10双精度秩阈值返回1，报告保留该差别。",
        "",
        f"W5原两拍常数完成{run['W5_pair_transition_evaluations']}次转移计算，"
        f"与3446174归档常数最大绝对差为{run['W5_maximum_gamma_error']:.3e}。",
        "",
        "| 模型 | 发送端，1起算 | γ两拍 | 原值回归误差 |",
        "|---|---:|---:|---:|",
    ]
    for row in pairs:
        lines.append(
            f"| {row['model']} | {row['sender_one_based']} | {float(row['gamma_pair']):.9f} | "
            f"{float(row['absolute_error']):.2e} |")
    lines += [
        "",
        f"五维状态实例在四拍完整活动窗枚举{window['legal_sequence_count']}个合法词，"
        f"解析粗下界γ/3为{window['proved_lower_bound']:.9f}，"
        f"枚举最小g为{window['enumerated_minimum_g']:.9f}。"
        "iid全I序列的g解析为零。严格正性由C1证明提供，枚举小数是数值实例。"
        "完整矩阵、符号式、逐例秩和结果见 [EXACT_WITNESSES.json](EXACT_WITNESSES.json)、"
        "[SYMBOLIC_TRANSITIONS.json](SYMBOLIC_TRANSITIONS.json) 和 [EXACT_CASES.csv](EXACT_CASES.csv)。",
        "",
        "## 覆盖面与后续批次",
        "",
        "所有全方向保证按实际报文能量归一化。没有有效报文的窗口标为无有效输入；"
        "没有奇偶自由度的窗口对非零有效输入给出g=0；删减了真实残差方向的接收器按实际W重算。",
        "",
        f"四维平台原归档的{four['archived_rows']}个逐边配置记录了二维输出闭合，"
        f"最大相对闭合残差为{four['maximum_archived_relative_closure_error']:.3e}。"
        "其实际恒定／六开四关输入的活动相邻映射为R_b−DR_a。"
        "C1的动态输入映射为R_bD−DR_a。"
        "本批核读原接口与证据，实际四维评分回归按第三批E执行。"
        "适用范围与阶段状态见 [SCOPE.csv](SCOPE.csv)。",
        "",
        "第二批继续C2、C3及独立证明审查。第三批继续一般扫描器概率命题D和二维／四维实际评分回归E。"
        "本批新增物理路径数、健康校准数均为0，所有确定性计算均注明实例身份。",
        "",
        "## 复算",
        "",
        f"环境为Python {run['python']}、NumPy {run['numpy']}、SciPy {run['scipy']}、SymPy {run['sympy']}。"
        "程序读取固定Git对象与3446174已保存的矩阵，不依赖外部W5工作树或Zotero。",
        "",
        "~~~powershell",
        "$env:PYTHONUTF8 = '1'",
        "$env:PYTHONDONTWRITEBYTECODE = '1'",
        "$env:OPENBLAS_NUM_THREADS = '1'",
        "# 在本目录执行，仓库须具有SOURCES.json列出的历史Git对象",
        f"uv run --with numpy=={run['numpy']} --with scipy=={run['scipy']} --with sympy=={run['sympy']} python -B audit_batch1.py",
        "uv run python -B build_batch1_report.py",
        "~~~",
        "",
        "冻结源文件的提交、Git blob和SHA-256见 [SOURCES.json](SOURCES.json)。"
        "脚本、环境和输出校验见 [RUN.json](RUN.json)。",
        "",
    ]
    (HERE/"RESULTS_ZH.md").write_text("\n".join(lines),encoding="utf-8",newline="\n")
    print(HERE/"RESULTS_ZH.md")


if __name__=="__main__":
    main()
