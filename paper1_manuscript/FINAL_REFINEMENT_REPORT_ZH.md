# 终稿定型核查报告

[终稿 main_2_3_6.pdf](main_2_3_6.pdf) · [主源码](main.tex) · [逐项数值审计](results/final_phase_trials_20261208/MANUSCRIPT_AUDIT.json)

## 章节与精度

英文稿共 11 页，6 章、8 个编号小节、6 张图、2 张主表。引言保留六段论证、三个设计问题和三项贡献，合并了引言与第 5 节中的重复表述以满足页数要求。第 2 节用一个编号小节统一表述系统、攻击与有限窗可检测条件，第 5 节保留三个小节。

正文采用 trajectory-level FAR、Monte Carlo trials 和 attack-window MSE。阈值与百分比保留两位小数，概率与信息证书保留三位小数。MSE 小于 1 时显示四位小数，1 到 100 之间显示两位小数，100 及以上显示一位小数。仿真和结果 CSV 使用完整计算精度，正文概率以近似号显示舍入值。

Algorithm 1 的循环行采用“for each time step k ≥ 1”。定理 2 陈述及证明中的三个位置均使用 Moore–Penrose 伪逆。文献 [17]、[21]、[22] 的 DOI 字段及生成书目已核对，[21] 为 10.1109/TCNS.2016.2573039。

## Periodic cycle 随机初相

在原有 6,144 次配对攻击试验及各 8,192 次校准、验证试验的同一物理状态和噪声上重跑 Periodic 单臂。每次试验独立均匀选择 I、J、−I、−J 中的初相，六条受监链路共享该初相，随后按固定四步周期切换。独立种子和源码 SHA-256 保存在运行回执中。[随机初相协议](results/final_phase_trials_20261208/PHASE_RECEIPT.json)

| 指标 | 随机初相结果 |
|---|---:|
| 阈值 | 22.17 |
| 验证 FAR | 5.29% |
| FAR 精确 95% 区间 | [4.81%, 5.79%] |
| 0° 三包逐边检出率 | 75.97% |
| +45° 三包逐边检出率 | 60.16% |
| 总体三包逐边检出率 | 78.71% |
| 第 52 拍五节点平均 MSE | 0.0707 |
| 攻击窗平均 MSE | 0.0573 |
| 攻击窗最大 MSE | 0.0754 |
| 恢复 MSE | 0.0504 |

按初相分层的验证 FAR 依次为 4.81%、5.01%、6.07%、5.25%。初相 2 的精确 95% 区间为 [5.07%, 7.19%]，这项初相敏感性已在正文报告。其他初相及总体区间见保存结果。[分层检验](results/final_phase_trials_20261208/PERIODIC_PHASE_SENSITIVITY.csv)

## 表 2 第 52 拍核对

全部值由起点 50 的 3,072 次试验计算，三个攻击方向等权。

| 方法 | 第 52 拍平均五节点 MSE |
|---|---:|
| Unprotected | 1.01 |
| Passive parity | 0.1344 |
| Haar rotation | 0.0759 |
| Diagonal signs | 0.0776 |
| Periodic cycle | 0.0707 |
| Fibonacci permutation | 0.0784 |
| IID axial | 0.0755 |
| Uniform no-repeat | 0.0662 |
| Weighted no-repeat | 0.0639 |

表 2 中的攻击均值与最大值使用各次试验的五节点、60 拍平均 MSE。恢复指标从各自首个干净包计算到第 149 拍，并对试验等权。[表格原始值](results/final_phase_trials_20261208/FUSION.csv) · [逐拍均值](results/final_phase_trials_20261208/MSE_TIME.csv)

## 图 5 与图 6

图 5(b) 空心圆表示均值，实心菱形表示最大值，淡色散点表示超过 0.1 的实际单次试验 MSE。散点横坐标由存档读取，纵向使用固定种子的轻微抖动以分开重合观测。审计重算了全部 6,144 次试验、九种方法的攻击窗均值，并核对全部 12,361 个超过 0.1 的观测。[全部试验均值](results/final_phase_trials_20261208/FIG5_TRIAL_MSE.csv)

图 6 使用统一主基准中 IID 攻击窗平均 MSE 最大的试验，方向 0°、起点 50、零基编号 730。该试验的 IID 攻击窗 MSE 为 4.31，配权方案为 0.0577。在 k=106，链路 34→17 已连续八拍使用恒等密钥，其分数为 2.28，低于表 1 对应阈值 22.13，因而被放行。IID 瞬时 MSE 为 254.8。相同物理试验中的配权方案以阈值 22.11 拒绝全部六条受攻链路，瞬时 MSE 为 0.0208。[试验选择记录](results/final_phase_trials_20261208/FIG6_SELECTION.json) · [逐拍曲线](results/final_phase_trials_20261208/FIG6_TRAJECTORY.csv) · [逐链路密钥与门控](results/final_phase_trials_20261208/FIG6_LINKS.csv)

六张图已逐张目视核对。图 1 的 Plant 位于 Sender 边界外，Receiver 边界包含解码、检测、门控和估计器。图 2 图例直接标注三个残差下界。图 3 同时标注发送端与接收端。图 4 包含八方法、功效菱形图例与 33.33% 基准线。图 5 使用放大瞬态、无内部图例的对数 inset 以及均值到最大值区间。图 6 采用配权深蓝、IID 暖橙与无攻击黑色虚线。

## 编译自检

- 两张主表共 17 行在最终 PDF 中的显示值与结果文件逐行一致。
- 全稿引言首次引用为 [1]–[28]，全文首次引用为 [1]–[34]，图 1–6 和表 1–2 连续。
- 最终日志没有未定义引用、重复标签、欠满盒或超满盒。
- 正文与 PDF 中未检出 path、pathwise、always-open、open gate、内部开发代号或未填写占位符。
- 8 小节、3 处伪逆、周期阈值与分层数据、最坏 IID 选择及图 5 散点已通过独立读回核验。

在稿件目录执行以下命令重建表格、图像、PDF 及审计。

    powershell -NoProfile -File build_main_2_3.ps1

从相同种子重跑 Periodic 随机初相单臂的命令如下。

    uv run --offline --no-project --with numpy --with scipy --with mpmath python -B scripts/check_periodic_phase.py --workers 5
