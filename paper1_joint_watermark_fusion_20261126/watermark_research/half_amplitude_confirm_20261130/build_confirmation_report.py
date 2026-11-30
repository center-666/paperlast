"""Build the human-readable confirmation homepage from locked machine tables."""
import csv
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
OUT=HERE/"confirm_split42"


def rows(name):
    with (OUT/name).open(encoding="utf-8",newline="") as stream:
        return list(csv.DictReader(stream))


def read(name):
    return json.loads((OUT/name).read_text(encoding="utf-8"))


def pp(value):
    return f"{100*float(value):.3f}"


def main():
    lock=json.loads((HERE/"HALF_AMPLITUDE_LOCK_SPLIT42.json").read_text(encoding="utf-8"))
    summary=read("HALF_AMPLITUDE_SUMMARY_RECEIPT.json")
    run=read("HALF_AMPLITUDE_CONFIRM_RECEIPT.json")
    comparisons=rows("HALF_AMPLITUDE_CONFIRM_COMPARISONS.csv")
    health=rows("HALF_AMPLITUDE_CONFIRM_HEALTH.csv")
    scenes=rows("HALF_AMPLITUDE_CONFIRM_SCENES.csv")
    mses=rows("HALF_AMPLITUDE_CONFIRM_MSE.csv")
    pairs=rows("HALF_AMPLITUDE_CONFIRM_EVENT_PAIRS.csv")
    main=next(row for row in comparisons if row["comparison"]=="A_minus_B")
    if summary["health_fairness_pass"] and float(main["lower95_pointwise"])>0:
        performance_conclusion=("健康公平筛查通过且主区间全正：支持在本任务锁定的 W5 不稳定模型与半幅值六格上，禁重复 A 提高实际扫描器早检率。")
    elif float(main["upper95_pointwise"])<0:
        performance_conclusion=("主区间全负：本次半幅值确认显示 iid B 的实际扫描器早检率更高。")
    else:
        performance_conclusion=("主区间跨零或接触零：本次半幅值确认未定出早检率方向。")
    if not summary["health_fairness_pass"]:
        performance_conclusion += " 健康误报公平筛查未通过，性能差的误报口径存疑。"
    lines=[
        "# W5 半幅值四态水印确认结果",
        "",
        "本报告由锁定版本的逐路径机器结果生成。主要比较为禁重复 A 减 iid B；正值表示 A 的前三报文逐边早检率更高。",
        "",
        f"锁定提交 `{lock['freeze_commit']}`，锁提交 `{run['lock_commit']}`；W5 只读依赖 `{lock['W5_frozen_commit']}`。确认根为 `{lock['seed_namespace_root']}`。",
        f"确认样本为每个场景 {lock['sample_size_per_scene']:,} 条路径、{lock['independent_batches_per_scene']} 个独立 32 路径批次；六格等权。",
        "",
        "## 主比较",
        "",
        "| 方法 | 六格等权逐边前三报文命中率 | 攻击路径数 |",
        "|---|---:|---:|",
    ]
    for arm,label in (("no_repeat","A 禁重复"),("iid","B iid"),("no_opposite","C 禁相反")):
        lines.append(f"| {label} | {pp(summary['arm_rates_equal_scene'][arm])}% | 25,344 |")
    lines += [
        "",
        f"唯一确认性差值 A−B 为 **{pp(main['difference_left_minus_right'])} 个百分点**，配对批次 bootstrap 95% 区间 [{pp(main['lower95_pointwise'])}, {pp(main['upper95_pointwise'])}] 个百分点。该区间条件于 split22 冻结阈值。",
        "",
        "| 次要对照 | 差值 | 95% 区间（点态描述） |",
        "|---|---:|---:|",
    ]
    for name,label in (("A_minus_C","A−C"),("C_minus_B","C−B")):
        row=next(x for x in comparisons if x["comparison"]==name)
        lines.append(f"| {label} | {pp(row['difference_left_minus_right'])} pp | [{pp(row['lower95_pointwise'])}, {pp(row['upper95_pointwise'])}] pp |")
    lines += ["", "## 健康误报公平性", "", "| 动力学 | 方法 | 误报路径 | FWER | 精确95%区间 | 冻结阈值 |", "|---|---|---:|---:|---:|---:|"]
    for row in health:
        lo,hi=json.loads(row["CI95"])
        lines.append(f"| {row['model']} | {row['arm']} | {row['hits']}/{row['paths']} | {pp(row['FWER'])}% | [{pp(lo)}, {pp(hi)}]% | {float(row['threshold']):.6f} |")
    lines += [
        "",
        f"按预登记点估计口径，A、B 均处于 4%–6% 且绝对差不超过 1 个百分点：**{'通过' if summary['health_fairness_pass'] else '未通过'}**。这是一项公平性筛查，不是 5% 风险保证。",
        "",
        "## 分方向与估计代价",
        "",
        "| 方向 | 方法 | 逐边前三报文命中率 |",
        "|---:|---|---:|",
    ]
    for angle in (0.0,-45.0,45.0):
        for arm in ("no_repeat","iid","no_opposite"):
            values=[float(row["early_link_rate"]) for row in scenes
                    if float(row["angle"])==angle and row["arm"]==arm]
            lines.append(f"| {angle:g}° | {arm} | {pp(sum(values)/len(values))}% |")
    lines += ["", "| 方法 | 攻击窗五节点 MSE 均值 | 中位数 | P99 | 最大值 | 恢复窗均值 | 首报后大幅误接纳路径 | 登记大损失路径 |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in mses:
        lines.append(f"| {row['arm']} | {float(row['attack_mean']):.6g} | {float(row['attack_median']):.6g} | {float(row['attack_p99']):.6g} | {float(row['attack_max']):.6g} | {float(row['recovery_mean']):.6g} | {row['late_large_accept_paths']}/25,344 | {row['registered_tail_paths']}/25,344 |")
    lines += ["", "| 比较 | 事件 | 左独有 | 右独有 | 两者都有 | 两者皆无 |", "|---|---|---:|---:|---:|---:|"]
    for row in pairs:
        lines.append(f"| {row['comparison']} | {row['event']} | {row['left_only']} | {row['right_only']} | {row['both']} | {row['neither']} |")
    lines += [
        "",
        "## 解释边界",
        "",
        "理论判断：在固定偶数维四态字母表、统一系统类 sym(D)≽αI、平稳均匀单拍边缘且正熵率的策略类中，最坏两拍未白化奇异值的极大极小值为 √2α；禁重复达到该值但不唯一，均匀三择只在禁重复策略中最大化熵率。",
        "",
        "本轮性能判断："+performance_conclusion,
        "",
        "几何预检中真实起点单模板功效 A/B/C 分别为 80.75%/69.94%/58.27%；这是按各臂冻结阈值与调度律加权的理论模板功效，不是实际扫描器主结果。主结论只由上面的新物理路径确认差值决定。",
        "",
        f"独立逐路径重建状态：`{json.loads((HERE/'HALF_AMPLITUDE_FINAL_VERIFY.json').read_text(encoding='utf-8'))['status']}`。逐路径表、场景表、配对事件表和压缩批次归档的 SHA-256 见本目录机器回执。",
        "",
    ]
    target=OUT/"HALF_AMPLITUDE_CONFIRM_RESULTS_ZH.md"
    target.write_text("\n".join(lines),encoding="utf-8",newline="\n")
    print(target)


if __name__=="__main__":
    main()
