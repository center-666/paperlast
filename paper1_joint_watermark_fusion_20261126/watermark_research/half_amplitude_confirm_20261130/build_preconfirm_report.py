"""Generate the preregistration-stage summary from hashed deterministic artifacts."""
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent


def read_json(name):
    return json.loads((HERE/name).read_text(encoding="utf-8"))


def read_csv(name):
    import csv
    with (HERE/name).open(encoding="utf-8",newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    pre=read_json("DEVELOPMENT_PRECHECK.json")
    geo=pre["deterministic_half_amplitude_geometry"]
    dev=read_csv("DEV_SCENE_PLANNING.csv")
    a2=read_json("theory/REVIEW.json")
    namespace=read_json("NAMESPACE_AUDIT.json")
    lines=[
        "# 第一篇第三批半幅值研究：锁前结果与设计判断",
        "",
        "工作区位于D盘。冻结理论基线为e6c9322，W5只读依赖为b5d2bb9。",
        "",
        "## A1 时标与几何核对",
        "",
        "对连续受扰的第s份报文，当前评分时刻为k_s=t_a+s−1。长度L窗口左端b_s=k_s−L+1，所以真实起点零起算偏移为o_s=L−s。W5的L=8时前三份报文偏移分别为7、6、5。评分结果随后用于本拍common-G门控和估计更新。",
        "",
        "| 报文序号 | 评分拍 | W5八报文窗口 | 健康／受扰份数 | 起点偏移 |",
        "|---:|---:|---|---:|---:|",
        "| 1 | t_a | [t_a−7,t_a] | 7／1 | 7 |",
        "| 2 | t_a+1 | [t_a−6,t_a+1] | 6／2 | 6 |",
        "| 3 | t_a+2 | [t_a−5,t_a+2] | 5／3 | 5 |",
        "",
        "起点50和65均使用上述相对时标。四维frontend从k=8开始使用完整滚动八报文窗。burst停止位于k=110；任务4在t=110、111、112的八报文窗还分别保留3、2、1份活动输入，t=113起整窗无有效输入。连续输入则到t=117才完全离开八报文窗。这些均以namespace85归档逐拍输入及评分回归核对，详见第三批E2表。",
        "",
        "半幅值几何确定性检查覆盖全部6个不稳定发送端、3个登记方向及全部64个四态三元组，即每方向384项；其中36项/发送端/方向满足禁重复。第三份报文的真实起点偏移5，真实模板秩均为2。输入波形先完成原登记能量归一，再整体缩放0.5，因此单窗口信号范数减半、平方能量严格乘0.25。",
        f"冻结split22阈值下，对登记方向和36个合法三态取最差，半幅值时最小真实起点单模板报警概率下界为 **{100*geo['minimum_half_amplitude_template_bound']:.4f}%**。该数是单个真实起点模板的概率界，实际扫描器还最大化其它候选，因此完整扫描概率不低于此值。逐发送端和码字读数见 HALF_AMPLITUDE_GEOMETRY.csv。",
        "按各臂自己的冻结阈值、调度支持及均匀发送端/方向加权，真实起点单模板功效为："
        + ", ".join(f"{arm} {100*value:.2f}%" for arm,value in
                     geo["equal_sender_direction_schedule_weight_true_template_power"].items())
        + "。A−B为10.81个百分点，属于单模板几何功效，不是主端点。",
        "",
        "## A2 最坏两拍奇异值定理",
        "",
        f"独立精确／数值审阅状态为 {a2['status']}。固定D公式的12种转移符号恒等式全部通过，m=2、4、6、8及非交换边界实例的最大SVD差为 {a2['maximum_svd_formula_error']:.3e}。",
        "",
        "在偶数报文维数、均匀单拍边缘、平稳、熵率严格为正的四态策略类中，C2系统类最坏未白化两拍奇异值的上确界为√2α。禁重复达到该值，但策略不唯一。最大熵率另有约束：全策略类的上限2 bit由iid达到且最坏裕量为0；禁重复类的上限log₂3 bit由均匀三择一阶Markov律取等。成对条件熵取等不自动保证熵率取等，确定性Euler回路反例已给出。详见理论稿与独立审查。",
        "",
        "## A3 文献差异",
        "",
        "Baldoni和Gallo使用Zotero全文并记录页码、公式号和PDF SHA。Zhou对照复用前序INTRO06核心页审计收据，本轮未重新打开PDF。Ji 2026仅获得出版社摘要与引言预览，全文定理重合仍未确定。文献对照把相关机制与本任务的极大极小目标分开。",
        "",
        "## 半幅值确认规模",
        "",
        "旧split21路径回放确认物理probe、共享uniform probe、路径编号与归档逐项完全一致。全幅值no-repeat评分的前三报文报警掩码也逐路径复现split21。半幅值每臂每路径的事件总范数比例误差为0，平方能量比例误差不超过2.78e−17。",
        "",
        f"split21半幅值开发回放中，A−B六格等权早检率差为 **{100*pre['A_minus_B_equal_scene_point_difference']:.3f}个百分点**。这只是样本量规划用的开发结果。",
        f"另在旧开发路径上逐臂、逐边、前三报文独立重建八个起点模板分数，共{pre['full_scanner_candidate_dominance']['comparisons']:,}个扫描/候选对照；完整扫描与候选最大值的最大绝对误差为{pre['full_scanner_candidate_dominance']['maximum_abs_reconstruction_error']:.3e}，扫描器不低于真实起点候选（容差2e−8）。",
        "",
        "| 场景 | 方向 | 起点 | 开发A−B | A命中/B未命中边 | A未命中/B命中边 | 批均值方差 |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in dev:
        lines.append(
            f"| {row['scene']} | {row['angle']}° | {row['onset']} | "
            f"{100*float(row['A_minus_B_path_mean']):.2f}pp | "
            f"{row['A_success_B_failure']} | {row['A_failure_B_success']} | "
            f"{float(row['A_minus_B_batch_variance']):.6f} |")
    lines += [
        "",
        f"直接按批均差方差规划得到每格{pre['sample_variance_batches_required']}批。考虑零差异格，另以每条路径“六边至少一边评分不同”的单侧95%精确上界规划，锁定每格 **{pre['confirm_batches_per_scene']}个独立32路径批次，即{pre['confirm_paths_per_scene']:,}条路径**。保守规划标准误为{100*pre['planned_standard_error_from_discordance_sensitivity']:.3f}个百分点。该保守界依赖确认路径之间独立以及同一批32路径独立；区间最终按预登记的完整批次bootstrap计算。",
        "",
        "确认计划总量为25,344条攻击路径及8,192条健康留出路径。六个场景均保留，包括−45°方向的零均值方向差。唯一确认性端点为A−B；健康公平筛查针对二者各自FWER点估计4%–6%、绝对差不超过1个百分点。",
        "",
        "## 锁前状态",
        "",
        f"namespace审计为{namespace['status']}。namespace41在首批写入前失败但已消耗随机流，保留失败回执并排除。W5 split21开发、split22阈值来源和新确认根彼此隔离；本轮新根为{namespace['new_root']}。",
        "",
        "A2和A3材料已完成。修复参考臂阈值键名后，协议、runner、summarizer、lock builder及独立读数器将按namespace42提交冻结并建立新锁；锁推送后才运行攻击与健康确认。namespace41不会进入分析。",
        "",
    ]
    (HERE/"RESULTS_BEFORE_LOCK_ZH.md").write_text(
        "\n".join(lines),encoding="utf-8",newline="\n")
    print(HERE/"RESULTS_BEFORE_LOCK_ZH.md")


if __name__=="__main__":
    main()
