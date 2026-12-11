# main_2_3_13 修订核查报告

日期为 2026-12-11，基线提交为 33ca77e，工作分支为 jfi-review-20261210。

## 数据与协议

- 按任务书采用直接转移上限 p=0.45，侧向概率为 0.275。加权单臂复用原有 6,144 次物理试验，并单独完成 8,192 次校准及 8,192 次健康验证。三拍检出率为 85.98%，均匀方案为 83.04%，配对增益为 2.94 个百分点，95% 区间为 [2.49,3.36] 个百分点。验证 FAR 为 5.13%。
- Zhou 的三方向检出率为 30.91%、88.94%、26.15%，等权均值为 48.67%。正文与 Table 1 均增加或明确 −45° 口径。矩阵公式、奇异值样本范围和解码能量均有结果文件对应。
- 周期对照采用每次试验抽取一次均匀初相、六发送端共享的协议，三拍检出率为 78.71%，k=52 MSE 为 0.0707，攻击窗均值为 0.0573，最大试验均值为 0.0754。
- Fibonacci 主表采用签名置换调度与共同 GLRT，检出率为 69.81%。源式创新检测器的独立结果为 56.53%，FAR 为 4.92%。
- 二态历史比较曾混用任意链路事件与链路平均事件。本轮按统一指标重新计算，二态为 95.05%，当前四态为 85.98%。二态减四态为 9.07 个百分点，95% 区间为 [8.68,9.46]。前期 MSE 分别为 0.07497、0.07962，时间窗及试验集合均已写明。四态的最小状态数结论以每态三个后继分支的设计要求为前提。

## 正文与图表

- 引言计 1213 个英文正文词，摘要计 147 个英文正文词。词数统计排除数学表达式与引用命令。正文按六节组织，保留两条主要理论结果、一个检测概率推论与门控误差应用命题。
- Theorem 2 直接陈述矩阵信息界，提取矩阵在证明中定义。检测概率结果合并为 Corollary 1，门控结果编号为 Proposition 3。
- Figure 4 图例已在图内，八拍能量图明确采用完整受攻窗口。Figures 5、6 与 Tables 1、2 由同一汇总程序生成。Fibonacci 和 Zhou 的图内引用分别为 [24]、[18]。
- 两态重算、Zhou 的方向均值与周期相位均可追溯。较早网络方向比较的统计值移出本轮主实验叙述，当前主图的确定性信息比较用于说明几何与白化信息的评价边界。
- 生成具有 S1–S4 和 Tables S1–S2 的独立补充材料。S2 的幅值结果与 S3 的丢包结果沿用此前固定参数，明确标示其参数与样本量。10% 丢包验证 FAR 为 5.63%，已如实说明。四维互补量测结果为一步后验协方差计算，四维信息界为另一固定模型的枚举证书。

## 编译验收

- 主稿为 12 页，补充材料为 2 页。主稿较此前 10–11 页的篇幅目标多 1 页。
- 34 篇参考文献首次出现编号为连续 1–34，零孤儿条目，零未解析交叉引用。Gallo 卷号为 177，Huang 卷号为 184，Horn 作者名为 R. A. Horn。
- 禁用术语检查通过，检查对象包含主稿源码、主稿 PDF 及补充材料。Overfull hbox 为 0，主稿保留 2 处 Underfull 排版提示。
- 全部七张图和两张表位于参考文献之前。已目视核对关键页面的图例、完整方法标签、算法循环、两张表和补充材料表格。

## 复算入口

在稿件目录执行以下命令可从已有结果重建表图、PDF 和核对表。

```powershell
uv run --python 3.13 --with numpy --with matplotlib python scripts/plot_bounded_geometry_scan.py
uv run --python 3.13 --with numpy --with scipy --with matplotlib --with mpmath python scripts/generate_main13_results.py
.\build_main_2_3_13.ps1
uv run --python 3.13 --with numpy --with scipy --with matplotlib --with mpmath python scripts/audit_main13.py
uv run --python 3.13 python scripts/export_main13_evidence.py
```

本轮实际仿真入口为 scripts/run_weighted_045.py 和 scripts/confirm_two_state_main13.py。输入与结果指纹见 results/main13/FILE_SHA256.json，逐项对应关系见 MAIN13_EVIDENCE_CHECK.csv，完整文本源码差异见 main_2_3_13_source.diff。
