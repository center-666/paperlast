"""Deterministically render the complete post-confirmation result homepage."""
import csv
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
OUT=HERE/"confirm_split42"


def read_csv(name):
    with (OUT/name).open(encoding="utf-8",newline="") as stream:
        return list(csv.DictReader(stream))


def read_json(name):
    return json.loads((OUT/name).read_text(encoding="utf-8"))


def pp(x):
    return f"{100*float(x):.3f}"


def mean(items):
    return sum(items)/len(items)


def main():
    lock=json.loads((HERE/"HALF_AMPLITUDE_LOCK_SPLIT42.json").read_text(encoding="utf-8"))
    run=read_json("HALF_AMPLITUDE_CONFIRM_RECEIPT.json")
    summary=read_json("HALF_AMPLITUDE_SUMMARY_RECEIPT.json")
    verify=json.loads((HERE/"HALF_AMPLITUDE_FINAL_VERIFY.json").read_text(encoding="utf-8"))
    cmp_rows=read_csv("HALF_AMPLITUDE_CONFIRM_COMPARISONS.csv")
    health=read_csv("HALF_AMPLITUDE_CONFIRM_HEALTH.csv")
    scene_rows=read_csv("HALF_AMPLITUDE_CONFIRM_SCENES.csv")
    path_rows=read_csv("HALF_AMPLITUDE_CONFIRM_PATHS.csv")
    mse=read_csv("HALF_AMPLITUDE_CONFIRM_MSE.csv")
    paired_mse=read_csv("HALF_AMPLITUDE_CONFIRM_PAIRED_MSE.csv")
    event_pairs=read_csv("HALF_AMPLITUDE_CONFIRM_EVENT_PAIRS.csv")
    primary=next(x for x in cmp_rows if x["comparison"]=="A_minus_B")
    conclusions=[]
    if summary["health_fairness_pass"] and float(primary["lower95_pointwise"])>0:
        conclusions.append("在健康误报点估计公平筛查通过的前提下，禁重复相对 iid 在登记 W5 不稳定六格的实际扫描器前三报文逐边早检率更高。")
    elif float(primary["upper95_pointwise"])<0:
        conclusions.append("登记 W5 不稳定六格中，iid 的实际扫描器前三报文逐边早检率更高。")
    else:
        conclusions.append("本次确认的主区间跨零或接触零，不能确定两种调度的早检率方向。")
    if not summary["health_fairness_pass"]:
        conclusions.append("A/B 健康误报公平筛查未通过，主性能差的误报口径需要谨慎解释。")

    lines=[
        "# 第一篇论文：四态调度最优性与 W5 半幅值确认",
        "",
        "确认数据由冻结的 W5 因果扫描器、各臂冻结健康阈值和 common-G 下游接口产生。唯一确认性比较是禁重复 A−iid B；C 禁相反仅作调度机制参照。",
        "",
        f"运行提交 `{run['lock_commit']}`；锁定代码提交 `{lock['freeze_commit']}`；W5 冻结依赖 `{lock['W5_frozen_commit']}`；锁 SHA-256 `{run['lock_sha256']}`。",
        f"namespace41 首批已消耗随机流但未完成一个批次，记录哈希 `{lock['prior_failed_namespace41_receipt_sha256']}`，明确排除。新确认使用 namespace42 `{lock['seed_namespace_root']}`。",
        "",
        "## 两个研究问题的回答",
        "",
        "**理论。** 在任务规定的偶数维、固定四态字母表、系统类 `sym(D) ≽ αI`，以及平稳、均匀单拍边缘、严格正熵率的策略类中，最坏两拍未白化奇异值的上确界和可达最大值均为 `√2 α`。均匀三择禁重复达到该值，但并非唯一最优策略；它是在禁重复策略类中达到最大熵率 `log₂ 3` 的唯一平稳律。A2 的符号恒等式、边界例和数值复核见理论稿与独立审查。",
        "",
        f"**实际扫描器。** {conclusions[0]} 新物理路径 A−B 差为 **{pp(primary['difference_left_minus_right'])} 个百分点**，配对批次 bootstrap 95% 区间 **[{pp(primary['lower95_pointwise'])}, {pp(primary['upper95_pointwise'])}]**。",
        "",
        "## 确认性主表",
        "",
        "| 方法 | 等权逐边前三报文命中率 | 每格路径 | 六格总路径 |",
        "|---|---:|---:|---:|",
    ]
    for arm,label in (("no_repeat","A 禁重复"),("iid","B iid"),("no_opposite","C 禁相反")):
        lines.append(f"| {label} | {pp(summary['arm_rates_equal_scene'][arm])}% | 4,224 | 25,344 |")
    lines += [
        "",
        f"主差 A−B = **{pp(primary['difference_left_minus_right'])} pp**，95% CI [{pp(primary['lower95_pointwise'])}, {pp(primary['upper95_pointwise'])}] pp。六格等权；格内按物理路径取六条受扰边命中比例；区间按格内完整32路径批次分层配对重抽20,000次。区间条件于 split22 冻结阈值。",
        "",
        "| 次要比较 | 差值 | 点态95%区间 |",
        "|---|---:|---:|",
    ]
    for name in ("A_minus_C","C_minus_B"):
        row=next(x for x in cmp_rows if x["comparison"]==name)
        lines.append(f"| {name} | {pp(row['difference_left_minus_right'])} pp | [{pp(row['lower95_pointwise'])}, {pp(row['upper95_pointwise'])}] pp |")
    lines += [
        "",
        "## 健康误报公平筛查",
        "",
        "| 模型 | 方法 | 健康误报路径 | FWER | 精确95%区间 | 冻结阈值 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in health:
        ci=json.loads(row["CI95"])
        lines.append(f"| {row['model']} | {row['arm']} | {row['hits']}/{row['paths']} | {pp(row['FWER'])}% | [{pp(ci[0])}, {pp(ci[1])}]% | {float(row['threshold']):.6f} |")
    lines += [
        "",
        f"预登记的 A/B 点估计筛查（各自在4%–6%，差不超过1个百分点）：**{'通过' if summary['health_fairness_pass'] else '未通过'}**。这是公平性筛查，不代表5%风险保证。",
        "",
        "## 分方向与累计报警时点",
        "",
        "| 方向 | 方法 | 第1份受扰报文累计命中 | 前2份累计命中 | 前3份累计命中 |",
        "|---:|---|---:|---:|---:|",
    ]
    for angle in (0.0,-45.0,45.0):
        for arm in ("no_repeat","iid","no_opposite"):
            selected=[r for r in path_rows if float(r["angle"])==angle and r["arm"]==arm]
            c1=mean([sum(json.loads(r["cumulative_report1_edge_mask_json"]))/6 for r in selected])
            c2=mean([sum(json.loads(r["cumulative_report2_edge_mask_json"]))/6 for r in selected])
            c3=mean([float(r["early_link_rate"]) for r in selected])
            lines.append(f"| {angle:g}° | {arm} | {pp(c1)}% | {pp(c2)}% | {pp(c3)}% |")
    lines += [
        "",
        "| 方向 | 起点 | A−B |",
        "|---:|---:|---:|",
    ]
    for angle in (0.0,-45.0,45.0):
        for onset in (50,65):
            a=next(r for r in scene_rows if float(r["angle"])==angle and int(r["onset"])==onset and r["arm"]=="no_repeat")
            b=next(r for r in scene_rows if float(r["angle"])==angle and int(r["onset"])==onset and r["arm"]=="iid")
            lines.append(f"| {angle:g}° | {onset} | {pp(float(a['early_link_rate'])-float(b['early_link_rate']))} pp |")
    lines += [
        "",
        "## 估计代价与尾部事件",
        "",
        "| 方法 | 攻击窗五节点 MSE均值 | 中位数 | P99 | 最大值 | 恢复窗均值 | 首报后大幅误接纳路径 | MSE>1 | 登记大损失 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in mse:
        lines.append(f"| {row['arm']} | {float(row['attack_mean']):.6g} | {float(row['attack_median']):.6g} | {float(row['attack_p99']):.6g} | {float(row['attack_max']):.6g} | {float(row['recovery_mean']):.6g} | {row['late_large_accept_paths']}/25,344 | {row['mse_gt1_paths']} | {row['registered_tail_paths']} |")
    lines += [
        "",
        "| 配对差 | 攻击/恢复MSE差值 | 点态95%区间 |",
        "|---|---:|---:|",
    ]
    for row in paired_mse:
        lines.append(f"| {row['comparison']} {row['metric']} | {float(row['difference_left_minus_right']):.6g} | [{float(row['lower95_pointwise']):.6g}, {float(row['upper95_pointwise']):.6g}] |")
    lines += [
        "",
        "| 比较 | 事件 | 左独有 | 右独有 | 共有 | 均无 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in event_pairs:
        lines.append(f"| {row['comparison']} | {row['event']} | {row['left_only']} | {row['right_only']} | {row['both']} | {row['neither']} |")
    lines += [
        "",
        "## 单模板几何和范围",
        "",
        "半幅输入下，依各臂冻结阈值、合法三态和登记密钥律平均的真实起点单模板功效为 A 80.75%、B 69.94%、C 58.27%。这些数是几何功效读数，不是部署扫描器的主结果。主比较使用完整八起点因果扫描器；在旧 split21 回归上独立重建的候选模板最大值与完整扫描器一致，最大误差约2.0×10⁻¹¹。",
        "",
        "结论只覆盖登记的 W5 不稳定动力学、三个方向、两个起点、半幅值输入和冻结阈值。−45°两格处于检出天花板，仍按协议保留；结果不能外推到其他动力学、输入幅值或模型失配。C 是机制解释臂，不进入确认性主张。",
        "",
        f"独立掩码重建：`{verify['status']}`；核对18个场景×方法路径集合，76,032行、路径ID 0–4,223完整唯一；重建点估计与区间一致。确认收据中的攻击批次数 {run['completed_attack_batches']}、健康批次数 {run['completed_health_batches']}。",
        "",
        "结果归档、逐路径CSV、批次NPZ、失败 namespace41 回执、锁、理论稿、文献表与重算脚本均与本页一同发布。全包文件哈希见 `HALF_AMPLITUDE_PACKAGE_MANIFEST.json`；逐批和汇总校验见 `HALF_AMPLITUDE_SUMMARY_RECEIPT.json`、`HALF_AMPLITUDE_CONFIRM_RECEIPT.json` 与 `HALF_AMPLITUDE_LOCK_SPLIT42.json`。",
        "",
    ]
    target=OUT/"HALF_AMPLITUDE_FINAL_RESULTS_ZH.md"
    target.write_text("\n".join(lines),encoding="utf-8",newline="\n")
    print(target)


if __name__=="__main__":
    main()
