# 第 2 批回传资料包

生成日期：2026-12-01。投稿模板参考此前稿件的 Elsevier elsarticle 体系，当前采用 final 5p 双栏模式。
行文与实验叙述参考稿为《An Exact Pre-Alarm Safety--Accuracy Boundary for Constant-Radius State Saturation》，文件 `D:\wenxian\paper1\paperlast_working_copy\JFI_paper_pre_submission_audit\manuscript\manuscript.tex`，其关键词包含 multiplicative watermarking。借鉴其 Elsevier frontmatter、模型和理论先于数值验证、实验先列评价协议再报告冻结点估计与数值来源、最后限定适用范围的组织方式。当前论文的技术内容与分节仍按本稿冻结结构，英文正文只使用主笔定稿。

## 1. 编译与绘图依赖

- build.ps1 编译成功，main.pdf 共 11 页。
- LaTeX Error：0。未定义引用警告：0。
- Overfull hbox 共 0 个，最大宽度 0.000 pt，超过10 pt者 0 个。
- TikZ 已安装：kpsewhich tikz.sty 返回 D:/Applications/MiKTeX/tex/latex/pgf/frontendlayer/tikz.sty。
- main.pdf 已包含 BibTeX 生成的参考文献表。
- ji2026projection 内部 equation-by-equation comparison note 已从 refs.bib 删除。未使用的 subcaption 已移除。

## 2. 自动生成 LaTeX 表格原文

### tables/primary_results.tex

```latex
\resizebox{\columnwidth}{!}{%
\begin{tabular}{lrr}
\toprule
Method & Detection rate (\%) & Attack paths \\
\midrule
No-repeat & 82.428 & 25\,344 \\
IID & 71.979 & 25\,344 \\
No-opposite & 60.371 & 25\,344 \\
\addlinespace
\multicolumn{3}{l}{A--B difference: +10.450 pp (95\% CI: +10.187, +10.716)} \\
\bottomrule
\end{tabular}%
}
```

### tables/directional_detection.tex

```latex
\resizebox{\columnwidth}{!}{%
\begin{tabular}{lrrrr}
\toprule
Direction & Method & Report 1 (\%) & Reports 1--2 (\%) & Reports 1--3 (\%) \\
\midrule
0 & No-repeat & 1.454 & 36.233 & 78.930 \\
0 & IID & 1.515 & 28.007 & 62.912 \\
0 & No-opposite & 1.509 & 17.673 & 46.135 \\
\addlinespace
-45 & No-repeat & 100.000 & 100.000 & 100.000 \\
-45 & IID & 100.000 & 100.000 & 100.000 \\
-45 & No-opposite & 100.000 & 100.000 & 100.000 \\
\addlinespace
45 & No-repeat & 0.801 & 25.442 & 68.355 \\
45 & IID & 0.882 & 20.015 & 53.024 \\
45 & No-opposite & 0.862 & 10.898 & 34.979 \\
\bottomrule
\end{tabular}%
}
```

### tables/health_fwer.tex

```latex
\resizebox{\columnwidth}{!}{%
\begin{tabular}{lrrrr}
\toprule
Model / method & Threshold & False-alarm paths & FWER (\%) & 95\% exact CI (\%) \\
\midrule
Unstable / No-repeat & 22.402829 & 189/4096 & 4.614 & [3.992, 5.302] \\
Unstable / IID & 22.191841 & 183/4096 & 4.468 & [3.856, 5.146] \\
Unstable / No-opposite & 22.198068 & 199/4096 & 4.858 & [4.220, 5.562] \\
Stable / No-repeat & 22.331487 & 192/4096 & 4.688 & [4.061, 5.380] \\
Stable / IID & 22.138843 & 204/4096 & 4.980 & [4.334, 5.692] \\
Stable / No-opposite & 22.312083 & 200/4096 & 4.883 & [4.243, 5.588] \\
\bottomrule
\end{tabular}%
}
```

### tables/baldoni_adaptation.tex

```latex
\resizebox{\columnwidth}{!}{%
\begin{tabular}{lrrr}
\toprule
Method & Attack paths & Three-packet detection (\%) & Healthy FWER (\%) \\
\midrule
No-repeat & 3,648 & 100.000 & 5.518 \\
Baldoni sender-local adaptation & 3,648 & 97.067 & 5.444 \\
\addlinespace
\multicolumn{4}{l}{No-repeat minus adaptation: +2.933 pp (95\% CI: +2.723, +3.139)} \\
\bottomrule
\end{tabular}%
}
```

### tables/estimation_and_tail.tex

```latex
\resizebox{\columnwidth}{!}{%
\begin{tabular}{lrrrrr}
\toprule
Method & Mean & Median & P99 & Maximum & Recovery mean \\
\midrule
No-repeat & 0.05674 & 0.05661 & 0.06731 & 0.07540 & 0.05044 \\
IID & 0.06896 & 0.05715 & 0.06944 & 33.42123 & 0.05046 \\
No-opposite & 0.10960 & 0.05806 & 0.98440 & 37.63940 & 0.05047 \\
\bottomrule
\end{tabular}%
}

\resizebox{\columnwidth}{!}{%
\begin{tabular}{lrrr}
\toprule
Event & A-only paths & B-only paths & Paired paths \\
\midrule
Post-alarm large acceptance & 0 & 73 & 25344 \\
Large-loss event & 0 & 42 & 25344 \\
\bottomrule
\end{tabular}%
}
```

### sections/05_experiments.tex

```latex
\section{Independent W5 Confirmation}
\label{sec:experiments}

\subsection{Benchmark and Evaluation Protocol}
We evaluate the no-repeat four-state schedule against uniform i.i.d. four-state scheduling on the unstable two-dimensional W5 network. The 50-node common-$G$ estimator receives reports over six directed attacked links. Each of the three attack directions ($0^\circ$, $-45^\circ$, and $+45^\circ$) is tested at onset times $t_a\in\{50,65\}$, giving six equally weighted scenario cells. The attack waveform is normalized as in the W5 protocol and then scaled by $0.5$, so its amplitude is halved and its squared energy is one quarter of the corresponding unit-amplitude input.

The state evolves as $x_{t+1}=A_Ux_t+w_t$, where
\[
A_U=\begin{bmatrix}1.08&0.05\\0.01&1.05\end{bmatrix},
\qquad w_t\sim\mathcal{N}(0,I_2).
\]
Node $j$ reports $y_{j,t}=H_jx_t+\epsilon_{j,t}$, with node-specific diagonal $H_j$ and $\epsilon_{j,t}\sim\mathcal{N}(0,0.5I_2)$. The six attacked directed links, in the model's zero-based node indexing, are $1\!\to\!0$, $3\!\to\!2$, $16\!\to\!15$, $31\!\to\!17$, $49\!\to\!14$, and $34\!\to\!17$. The same physical process-noise and measurement-noise trajectories are used across methods within each paired path.

At the decision times of interest the scanner uses $L=8$ reports, so $p=16$, $\operatorname{rank}(O_8)=2$, and $p_\perp=14$. The composite map $W_j$ whitens the full parity support for sender $j$. On link $j\to i$ the whitened observation is $u_{ij,k}=W_jY_{ij,k}$, the W5 instance of $Z_k$ in \eqref{eq:Z_k}. For a candidate onset offset $\ell\in\{0,\ldots,7\}$, the template block at window index $r$ is zero for $r<\ell$ and equals $M_{j,k-7+r}D_j^{r-\ell}$ for $r\ge\ell$, where $D_j=H_jAH_j^{-1}$. The statistic $S_{ij,k}$ is the maximum squared projection in \eqref{eq:scanner_score} over these eight templates. For either onset $t_a$, the first three attacked reports are scored at $t_a,t_a+1,t_a+2$. Their true onset offsets are $7,6,5$, and the true template at the third report has rank two.

For each schedule, the receiver uses its own legitimate key sequence and a threshold calibrated on separate healthy trajectories for a target pathwise false-alarm rate of $5\%$. The thresholds and independent healthy-holdout rates are reported in Table~\ref{tab:health_fwer}. An alarm occurs only when the scanner score strictly exceeds the threshold. Key randomization is coupled according to the W5 sampling design. The primary endpoint is computed by averaging, within each path, the first-three-packet alarm indicators over the six attacked links and then averaging the path-level values equally across the six cells. Each cell contains $4{,}224$ paths, for $25{,}344$ paired paths per schedule. We form the $95\%$ interval with $20{,}000$ stratified paired bootstrap replicates, resampling complete 32-path batches within each cell. The interval is conditional on the separately calibrated thresholds.

We also evaluate the no-opposite schedule in Fig.~\ref{fig:transition_support}. It excludes transitions between opposite states and allows self-transitions. Both constrained Markov schedules have entropy rate $\log_2 3$ bits per packet, so the comparison tests the effect of changing the allowed transitions at the same entropy rate.

\subsection{Primary Detection Result and Healthy False-Alarm Rates}
Table~\ref{tab:health_fwer} reports pathwise false-alarm rates on independent healthy holdout trajectories. For the unstable model, the rates were $4.614\%$ under no-repeat scheduling and $4.468\%$ under i.i.d. scheduling, based on $4{,}096$ paths per method. Their difference is $0.146$ percentage points, and both rates lie within the $4\%$--$6\%$ operating range. The table also reports the stable-model holdout results and the no-opposite arm.

\begin{table}[!t]
\centering
\caption{Pathwise False-Alarm Rates on Independent Healthy Holdout Trajectories}
\label{tab:health_fwer}
\input{tables/health_fwer}
\end{table}

Table~\ref{tab:primary_results} gives the primary comparison. Across the six equally weighted cells, the causal scanner raises at least one alarm in the first three reports on $82.428\%$ of attacked links under no-repeat scheduling and $71.979\%$ under i.i.d. scheduling. The paired increase is $10.450$ percentage points, with a $95\%$ bootstrap interval of $[10.187,10.716]$ percentage points. All six cells contribute to this estimate, including the $-45^\circ$ cells, where both schedules reach the detection ceiling.

\begin{table}[!t]
\centering
\caption{Primary Three-Packet Per-Edge Detection Comparison on W5}
\label{tab:primary_results}
\input{tables/primary_results}
\end{table}

\subsection{Directional Evolution, Ablation, and External Context}
Table~\ref{tab:directional_detection} and Fig.~\ref{fig:cumulative_detection} show how detection accumulates across the first three attacked reports. At report one, the no-repeat and i.i.d. rates are close for $0^\circ$ ($1.454\%$ and $1.515\%$) and $+45^\circ$ ($0.801\%$ and $0.882\%$), consistent with their common uniform single-state distribution. The separation appears by report two. At $0^\circ$, the cumulative rates are $36.233\%$ and $28.007\%$, and at $+45^\circ$ they are $25.442\%$ and $20.015\%$. By report three, the rates reach $78.930\%$ versus $62.912\%$ at $0^\circ$ and $68.355\%$ versus $53.024\%$ at $+45^\circ$. Both schedules detect all $-45^\circ$ cases at the first report. The timing of the increase is consistent with the two-step transition mechanism, while the per-packet curves alone do not identify a causal mediation effect.

The no-opposite arm reaches $60.371\%$ over the same half-amplitude paths, below both no-repeat and i.i.d. scheduling despite its equal entropy rate with no-repeat. Together, these results show that the identity of the excluded transitions matters for this W5 operating point.

\begin{table}[!t]
\centering
\caption{Cumulative Per-Edge Detection Rates by Direction}
\label{tab:directional_detection}
\input{tables/directional_detection}
\end{table}

\begin{figure*}[!t]
\centering
\includegraphics[width=\textwidth]{cumulative_detection_by_direction.pdf}
\caption{Cumulative per-edge detection over the first three attacked reports in the W5 half-amplitude benchmark. The no-opposite schedule has the same entropy rate as no-repeat scheduling but the lowest aggregate three-report detection rate, illustrating the role of transition support. All three methods reach $100\%$ on the $-45^\circ$ direction.}
\label{fig:cumulative_detection}
\end{figure*}

A sender-local adaptation of Baldoni et al.'s Pendubot codebook and $p$-Fibonacci schedule was evaluated at a separate W5 operating point~\cite{baldoni2021fibonacci}. Table~\ref{tab:baldoni_adaptation} reports the early-detection and healthy false-alarm results from that comparison. It uses the six-matrix codebook in a sender-local two-dimensional implementation with a common receiver, rather than reproducing the original centralized Pendubot architecture. The local schedule draws $p$ uniformly from $\{1,\ldots,1000\}$ and refreshes it every five reports, and draws $n$ uniformly from $\{0,\ldots,999\}$ at each report because the Pendubot example does not specify the support of $n$. The comparison is separate from the half-amplitude primary experiment.

\begin{table}[!t]
\centering
\caption{Baldoni Sender-Local Adaptation at a Separate W5 Operating Point}
\label{tab:baldoni_adaptation}
\input{tables/baldoni_adaptation}
\par\smallskip
\footnotesize Sender-local adaptation of the six-matrix Pendubot codebook and $p$-Fibonacci schedule. The comparison uses $3{,}648$ paths per method and a common receiver.
\end{table}
```

引用图文件：figures/cumulative_detection_by_direction.pdf 与 figures/attack_mse_tail_ccdf.pdf；对应 PNG 预览位于同一目录。第 2 节与第 3 节的系统架构图和转移拓扑图由 figures/link_architecture.tex 与 figures/transition_support.tex 绘制。攻击窗 MSE CCDF 数据由 split42 逐路径 MSE 生成。

## 3. W5 模型参数、图拓扑和受扰边

- 50个节点，二维状态、二维报文，时域150拍。不稳定矩阵 A_U=[[1.08, 0.05], [0.01, 1.05]]；稳定矩阵 A_S=[[0.95, 0.02], [0.02, 0.97]]；Q=[[1.0, 0.0], [0.0, 1.0]]；所有节点 R_j=0.5 I_2。
- 全部节点量测矩阵 H_j 均为对角阵，以下列出50个节点的完整对角元。受扰发送端以 Yes 标记。

| Node j (zero-based) | h1 | h2 | Disturbed sender |
|---:|---:|---:|:---:|
| 0 | 1.187270059423681 | 1.475357153204958 |  |
| 1 | 1.365996970905702 | 1.299329242098518 | Yes |
| 2 | 1.078009320221218 | 1.077997260168101 |  |
| 3 | 1.0290418060841 | 1.433088072887468 | Yes |
| 4 | 1.300557505871604 | 1.354036288898023 |  |
| 5 | 1.010292247147901 | 1.484954926080997 |  |
| 6 | 1.416221320400211 | 1.106169555339138 |  |
| 7 | 1.09091248360355 | 1.091702254926717 |  |
| 8 | 1.152121121479769 | 1.262378215816119 |  |
| 9 | 1.215972509321058 | 1.145614570099021 |  |
| 10 | 1.30592644736119 | 1.069746930326021 |  |
| 11 | 1.146072324267609 | 1.183180921646846 |  |
| 12 | 1.228034992108518 | 1.392587980696507 |  |
| 13 | 1.09983689107918 | 1.257117219206806 |  |
| 14 | 1.296207284431021 | 1.023225206359999 |  |
| 15 | 1.303772425950719 | 1.085262061843646 |  |
| 16 | 1.03252579649264 | 1.474442768626667 | Yes |
| 17 | 1.48281601653728 | 1.404198674058231 |  |
| 18 | 1.152306884586685 | 1.048836057003192 |  |
| 19 | 1.342116513256078 | 1.220076246869801 |  |
| 20 | 1.06101911742239 | 1.247588455055635 |  |
| 21 | 1.017194260557609 | 1.454660201039391 |  |
| 22 | 1.129389990800008 | 1.331261142176991 |  |
| 23 | 1.155855538044706 | 1.260034010588905 |  |
| 24 | 1.27335513967164 | 1.092427227762764 |  |
| 25 | 1.484792313882279 | 1.387566411680557 |  |
| 26 | 1.469749470782095 | 1.447413675213824 |  |
| 27 | 1.298949989405543 | 1.460937117511558 |  |
| 28 | 1.04424625102596 | 1.097991431209573 |  |
| 29 | 1.022613644455269 | 1.162665165381632 |  |
| 30 | 1.194338644844741 | 1.135674515886948 |  |
| 31 | 1.414368754575965 | 1.178376663346795 | Yes |
| 32 | 1.14046725484369 | 1.271348041579124 |  |
| 33 | 1.070462112487381 | 1.40109849037702 |  |
| 34 | 1.037275321839885 | 1.493443468300259 | Yes |
| 35 | 1.386122384648329 | 1.099357840767086 |  |
| 36 | 1.002761058561801 | 1.407730714227417 |  |
| 37 | 1.353428671923809 | 1.364503584020494 |  |
| 38 | 1.385635173342973 | 1.037022325867045 |  |
| 39 | 1.179232864272136 | 1.057934529762565 |  |
| 40 | 1.431551712937797 | 1.311649063413779 |  |
| 41 | 1.165449012426325 | 1.031779175143012 |  |
| 42 | 1.155491160857831 | 1.162591661013374 |  |
| 43 | 1.364803089169032 | 1.318778735677607 |  |
| 44 | 1.443606371288163 | 1.236107462580975 |  |
| 45 | 1.059797122969151 | 1.356622393611497 |  |
| 46 | 1.380392524308449 | 1.280638598784748 |  |
| 47 | 1.385483589977281 | 1.246897798182195 |  |
| 48 | 1.261366414690997 | 1.213770509179275 |  |
| 49 | 1.012709563372048 | 1.053945713496652 | Yes |

受扰链路映射如下。

| 有向物理链路 | Receiver 零/一基 | Sender 零/一基 | h1 | h2 |
|---|---:|---:|---:|---:|
| 1->0 | 0/1 | 1/2 | 1.365996970905702 | 1.299329242098518 |
| 3->2 | 2/3 | 3/4 | 1.0290418060841 | 1.433088072887468 |
| 16->15 | 15/16 | 16/17 | 1.03252579649264 | 1.474442768626667 |
| 31->17 | 17/18 | 31/32 | 1.414368754575965 | 1.178376663346795 |
| 49->14 | 14/15 | 49/50 | 1.012709563372048 | 1.053945713496652 |
| 34->17 | 17/18 | 34/35 | 1.037275321839885 | 1.493443468300259 |

- 几何图 seed=42，半径=0.31，connected=True，配置边数=298，节点度范围=[2,18]，邻接矩阵对称=True。
- 六条受扰链路按冻结次序为 1->0, 3->2, 16->15, 31->17, 49->14, 34->17；零起算 receiver-sender pairs 为 (0,1), (2,3), (15,16), (17,31), (14,49), (17,34)。
- 攻击为[t=50,t=110)，三个方向0°、−45°、+45°，两个起点50、65，共六格。输入按原协议归一后乘0.5，故位移范数比0.5、平方能量比0.25。
- configuration_snapshot 标记为从哈希固定历史源重新生成，不是原始 logged-run snapshot。配置SHA-256 c25437077cb73ac2332160e55f6183550bb8fc5318d93bb32c183a11d661b50d。

## 4. split22 冻结阈值机制

- split22 namespace=[20261126, 61783, 22]；每模型校准路径4096，健康留出4096。整路径FWER目标=5.00%，顺序统计量rank=3893（1-based）。
- 校准事件为健康整路径在决策拍5–149、六条监测边任一报警。每种exact匹配编码臂、每种动力学分别固定阈值，报警条件严格为score > threshold。split42不重新估阈值。

| Dynamics | Arm | Exact threshold | Calibration paths | Rank | Target FWER |
|---|---|---:|---:|---:|---:|
| unstable | no_repeat | 22.4028285285765 | 4096 | 3893 | 0.05 |
| unstable | iid | 22.191840898828 | 4096 | 3893 | 0.05 |
| unstable | no_opposite | 22.1980680673659 | 4096 | 3893 | 0.05 |
| stable | no_repeat | 22.3314874449003 | 4096 | 3893 | 0.05 |
| stable | iid | 22.1388430954203 | 4096 | 3893 | 0.05 |
| stable | no_opposite | 22.3120826525382 | 4096 | 3893 | 0.05 |

## 5. split42 分析分母

- 唯一确认性比较A−B。namespace根=[20261130, 883701, 42]。每格4,224条攻击路径，132个32路径批次。健康留出每动力学4,096条。
- 路径内先平均六条受扰边前三报文命中指示，再六格等权汇总。主区间为六格内整批配对bootstrap，20,000次，条件于split22阈值。
- C禁相反为描述性次要比较。逐路径表76,032行。结果生成锁SHA-256 79d8f8298be3ace948284ab99f48d785bebf9a6e48702873519a5f16593fd030。

## 6. 冻结结果文档原文

### W5 半幅值最终结果

提交=31bf5e317fd23bb1b7184cb409149dd32c36ee51；路径=paper1_joint_watermark_fusion_20261126/watermark_research/half_amplitude_confirm_20261130/confirm_split42/HALF_AMPLITUDE_FINAL_RESULTS_ZH.md；文本SHA-256=cca648a980d27e13b25d13df6b9459e35c7931464e0a97784f8fe67919974e4f。

````markdown
# 第一篇论文：四态调度最优性与 W5 半幅值确认

确认数据由冻结的 W5 因果扫描器、各臂冻结健康阈值和 common-G 下游接口产生。唯一确认性比较是禁重复 A−iid B；C 禁相反仅作调度机制参照。

运行提交 `c30594c27f4b6065323fa52475631f51e9a72ce9`；锁定代码提交 `8b07906443178b54aea2def8b3b8ba5016a8da9d`；W5 冻结依赖 `b5d2bb9db633dc30a607a493ff4964fc30b9f5c3`；锁 SHA-256 `79d8f8298be3ace948284ab99f48d785bebf9a6e48702873519a5f16593fd030`。
namespace41 首批已消耗随机流但未完成一个批次，记录哈希 `e1442205ca60d1a7cfb5940a9b9df275fefa11e21b6241f4d1154520aad6ffff`，明确排除。新确认使用 namespace42 `[20261130, 883701, 42]`。

## 两个研究问题的回答

**理论。** 在任务规定的偶数维、固定四态字母表、系统类 `sym(D) ≽ αI`，以及平稳、均匀单拍边缘、严格正熵率的策略类中，最坏两拍未白化奇异值的上确界和可达最大值均为 `√2 α`。均匀三择禁重复达到该值，但并非唯一最优策略；它是在禁重复策略类中达到最大熵率 `log₂ 3` 的唯一平稳律。A2 的符号恒等式、边界例和数值复核见理论稿与独立审查。

**实际扫描器。** 在健康误报点估计公平筛查通过的前提下，禁重复相对 iid 在登记 W5 不稳定六格的实际扫描器前三报文逐边早检率更高。 新物理路径 A−B 差为 **10.450 个百分点**，配对批次 bootstrap 95% 区间 **[10.187, 10.716]**。

## 确认性主表

| 方法 | 等权逐边前三报文命中率 | 每格路径 | 六格总路径 |
|---|---:|---:|---:|
| A 禁重复 | 82.428% | 4,224 | 25,344 |
| B iid | 71.979% | 4,224 | 25,344 |
| C 禁相反 | 60.371% | 4,224 | 25,344 |

主差 A−B = **10.450 pp**，95% CI [10.187, 10.716] pp。六格等权；格内按物理路径取六条受扰边命中比例；区间按格内完整32路径批次分层配对重抽20,000次。区间条件于 split22 冻结阈值。

| 次要比较 | 差值 | 点态95%区间 |
|---|---:|---:|
| A_minus_C | 22.057 pp | [21.805, 22.312] pp |
| C_minus_B | -11.608 pp | [-11.882, -11.324] pp |

## 健康误报公平筛查

| 模型 | 方法 | 健康误报路径 | FWER | 精确95%区间 | 冻结阈值 |
|---|---|---:|---:|---:|---:|
| unstable | no_repeat | 189/4096 | 4.614% | [3.992, 5.302]% | 22.402829 |
| unstable | iid | 183/4096 | 4.468% | [3.856, 5.146]% | 22.191841 |
| unstable | no_opposite | 199/4096 | 4.858% | [4.220, 5.562]% | 22.198068 |
| stable | no_repeat | 192/4096 | 4.688% | [4.061, 5.380]% | 22.331487 |
| stable | iid | 204/4096 | 4.980% | [4.334, 5.692]% | 22.138843 |
| stable | no_opposite | 200/4096 | 4.883% | [4.243, 5.588]% | 22.312083 |

预登记的 A/B 点估计筛查（各自在4%–6%，差不超过1个百分点）：**通过**。这是公平性筛查，不代表5%风险保证。

## 分方向与累计报警时点

| 方向 | 方法 | 第1份受扰报文累计命中 | 前2份累计命中 | 前3份累计命中 |
|---:|---|---:|---:|---:|
| 0° | no_repeat | 1.454% | 36.233% | 78.930% |
| 0° | iid | 1.515% | 28.007% | 62.912% |
| 0° | no_opposite | 1.509% | 17.673% | 46.135% |
| -45° | no_repeat | 100.000% | 100.000% | 100.000% |
| -45° | iid | 100.000% | 100.000% | 100.000% |
| -45° | no_opposite | 100.000% | 100.000% | 100.000% |
| 45° | no_repeat | 0.801% | 25.442% | 68.355% |
| 45° | iid | 0.882% | 20.015% | 53.024% |
| 45° | no_opposite | 0.862% | 10.898% | 34.979% |

| 方向 | 起点 | A−B |
|---:|---:|---:|
| 0° | 50 | 16.031 pp |
| 0° | 65 | 16.004 pp |
| -45° | 50 | 0.000 pp |
| -45° | 65 | 0.000 pp |
| 45° | 50 | 15.037 pp |
| 45° | 65 | 15.625 pp |

## 估计代价与尾部事件

| 方法 | 攻击窗五节点 MSE均值 | 中位数 | P99 | 最大值 | 恢复窗均值 | 首报后大幅误接纳路径 | MSE>1 | 登记大损失 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| no_repeat | 0.0567391 | 0.0566111 | 0.0673111 | 0.0753991 | 0.0504438 | 0/25,344 | 0 | 0 |
| iid | 0.0689643 | 0.0571534 | 0.0694392 | 33.4212 | 0.0504557 | 73/25,344 | 42 | 42 |
| no_opposite | 0.109599 | 0.0580636 | 0.9844 | 37.6394 | 0.0504712 | 490/25,344 | 251 | 251 |

| 配对差 | 攻击/恢复MSE差值 | 点态95%区间 |
|---|---:|---:|
| A_minus_B attack_five_mse | -0.0122252 | [-0.0177024, -0.00758387] |
| A_minus_B recovery_five_mse | -1.18946e-05 | [-2.6092e-05, -1.73605e-06] |
| A_minus_C attack_five_mse | -0.0528604 | [-0.062109, -0.0443127] |
| A_minus_C recovery_five_mse | -2.74136e-05 | [-4.30699e-05, -1.41125e-05] |
| C_minus_B attack_five_mse | 0.0406352 | [0.0312786, 0.050082] |
| C_minus_B recovery_five_mse | 1.5519e-05 | [2.46621e-07, 2.9807e-05] |

| 比较 | 事件 | 左独有 | 右独有 | 共有 | 均无 |
|---|---|---:|---:|---:|---:|
| A_minus_B | late | 0 | 73 | 0 | 25271 |
| A_minus_B | mse_gt1 | 0 | 42 | 0 | 25302 |
| A_minus_B | registered_tail | 0 | 42 | 0 | 25302 |
| A_minus_C | late | 0 | 490 | 0 | 24854 |
| A_minus_C | mse_gt1 | 0 | 251 | 0 | 25093 |
| A_minus_C | registered_tail | 0 | 251 | 0 | 25093 |
| C_minus_B | late | 472 | 55 | 18 | 24799 |
| C_minus_B | mse_gt1 | 241 | 32 | 10 | 25061 |
| C_minus_B | registered_tail | 241 | 32 | 10 | 25061 |

## 单模板几何和范围

半幅输入下，依各臂冻结阈值、合法三态和登记密钥律平均的真实起点单模板功效为 A 80.75%、B 69.94%、C 58.27%。这些数是几何功效读数，不是部署扫描器的主结果。主比较使用完整八起点因果扫描器；在旧 split21 回归上独立重建的候选模板最大值与完整扫描器一致，最大误差约2.0×10⁻¹¹。

结论只覆盖登记的 W5 不稳定动力学、三个方向、两个起点、半幅值输入和冻结阈值。−45°两格处于检出天花板，仍按协议保留；结果不能外推到其他动力学、输入幅值或模型失配。C 是机制解释臂，不进入确认性主张。

独立掩码重建：`PASS_independent_half_amplitude_pathwise_reconstruction`；核对18个场景×方法路径集合，76,032行、路径ID 0–4,223完整唯一；重建点估计与区间一致。确认收据中的攻击批次数 792、健康批次数 256。

结果归档、逐路径CSV、批次NPZ、失败 namespace41 回执、锁、理论稿、文献表与重算脚本均与本页一同发布。全包文件哈希见 `HALF_AMPLITUDE_PACKAGE_MANIFEST.json`；逐批和汇总校验见 `HALF_AMPLITUDE_SUMMARY_RECEIPT.json`、`HALF_AMPLITUDE_CONFIRM_RECEIPT.json` 与 `HALF_AMPLITUDE_LOCK_SPLIT42.json`。
````

### Baldoni W5 本地适配确认

提交=5004167343d7da884d2bb60363cd35bb7819d0d6；路径=paper1_joint_watermark_fusion_20261126/watermark_research/BALDONI_W5_CONFIRM_RESULTS_V10_ZH.md；文本SHA-256=c3fd07c22e1027ad94dbd0e37c629767623891945ea03063cd121481944e7801。

````markdown
# Baldoni 时变编码对照：split40 独立确认

## 结论

在预先冻结的六个不稳定 W5 场景中，禁止相邻重复四态旋转 A 的前三份受扰报文逐边检出率为 **100.00%**。Baldoni Pendubot 六矩阵的发送端局部二维适配 C 为 **97.07%**。按场景等权、每条路径先对六条受扰边取平均，A−C 为 **+2.933 个百分点**，锁定的 95% 分层批次 bootstrap 区间为 **[+2.723, +3.139] 个百分点**。

同一健康误报标准下，A 与 C 的独立健康留出 FWER 分别为 **5.518%** 和 **5.444%**，点差为 **0.073 个百分点**。两者均落在预登记的 4%–6% 点估计范围内，差异小于 1 个百分点。A 的受扰窗 MSE 比 C 低 **0.000886**，95% 配对区间为 **[−0.001069, −0.000742]**。恢复窗差为 −9.12×10⁻⁸，区间跨零。

相同四态字母表配 Baldoni 式 p-Fibonacci mod-4 调度 D 的前三报文检出率为 **97.245%**，A−D 为 **+2.755 个百分点**，95% 区间为 **[+2.536, +2.970]**。D 的受扰窗平均 MSE 为 **0.14364**，受 1 条大损失路径影响。A 为 0.05699。A−D 的 MSE 差为 −0.08665，区间为 **[−0.15547, −0.03456]**。D 在 3,648 条不稳定确认路径中有 **33 条**首报后大幅受扰报文误接纳路径和 **22 条**登记大损失路径，A 两项均为 0。配对 McNemar 精确检验分别为 p=2.33×10⁻¹⁰ 和 p=4.77×10⁻⁷。

据此，确认数据支持禁重复规则在登记 W5 不稳定适用格中，相对 Baldoni 本地适配和同四态文献式调度有更高的早期检出率。A 相对 C 的晚报后大幅误接纳差为 0/3,648 对 1/3,648，配对检验 p=1.0，当前数据不支持 A 在该次要事件上胜过 C。A/C 相对 D 的事件差异很强。结论限于本平台、共同匹配接收器、登记扰动和发送端局部适配范围。

## 冻结比较与样本

- 分支 `baldoni-二维对照审计-20261129`。代码冻结提交 `4544286`，split40 预确认锁提交 `a662900`。
- split40 每个格 608 条独立攻击路径，分为 19 个 32 路径批次。共有六个不稳定确认格，每臂合计 3,648 条。健康阈值校准及独立留出每模型、每臂各 4,096 条。
- A 为禁相邻重复四态旋转。C 为 Baldoni Pendubot 原文六个可行矩阵及 p-Fibonacci 调度的 sender-local 二维适配。D 固定 A 的四态字母表并用 p-Fibonacci mod-4 调度。A−C 是唯一主比较，A−D 为机制次比较。
- 健康阈值按整路径 max-score 的 95% 目标序位统计量独立校准，报警条件为严格大于阈值。A/C 不稳定格 FWER 点估计差符合预登记公平标准。
- 逐路径端点由独立只读脚本从路径掩码和损失字段重算。A−C 早检差的独立重算为 +2.9331 个百分点，独立批次 bootstrap 区间为 [+2.7184, +3.1478] 个百分点，与锁定汇总区间接近。

## 比较读数

| 不稳定确认臂 | 前三报文逐边检出率 | 攻击窗 MSE 均值 | 中位数 | P99 | 最大值 | 首报后大幅误接纳 | 登记尾部事件 | 恢复窗 MSE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A 禁重复四态 | 100.000% | 0.056986 | 0.056881 | 0.068356 | 0.076783 | 0/3648 | 0/3648 | 0.050374 |
| C Baldoni 六矩阵适配 | 97.067% | 0.057873 | 0.057606 | 0.072115 | 0.315368 | 1/3648 | 0/3648 | 0.050374 |
| D 四态文献式调度 | 97.245% | 0.143639 | 0.057578 | 0.176017 | 92.373450 | 33/3648 | 22/3648 | 0.050498 |

A−C 的 MSE 配对差为 −0.000886，95% 区间 [−0.001069, −0.000742]。A−D 的差为 −0.086652，区间 [−0.155471, −0.034561]。D 的均值与最大值显示少数极端路径对总体均值有显著影响，因此中位数和尾部读数同时保留。

| 模型与编码 | 健康报警路径 | 留出路径数 | FWER | 精确二项 95% 区间 | 健康 MSE |
|---|---:|---:|---:|---:|---:|
| 不稳定 A | 226 | 4096 | 5.518% | [4.838%, 6.261%] | 0.048984 |
| 不稳定 C | 223 | 4096 | 5.444% | [4.769%, 6.184%] | 0.048984 |
| 不稳定 D | 215 | 4096 | 5.249% | [4.586%, 5.977%] | 0.048984 |
| 稳定 A | 188 | 4096 | 4.590% | [3.969%, 5.276%] | 0.048930 |
| 稳定 D | 204 | 4096 | 4.980% | [4.334%, 5.692%] | 0.048930 |

稳定模型没有 Baldoni 构造所需的不稳定模态，因此不运行 C，也不纳入 A−C 主比较。稳定 A/D 数据仅为工程描述。

## 调度核对

确认中 C/D 共用同一发送端级 p/n 随机流，再分别对 6 态和 4 态取模。p 每五拍更新一次，n 每拍抽取一次。冻结运行器保存的 p/n 诊断列为空，因为运行器未保留局部调度对象。独立审计根据锁定 split40 种子和冻结调度函数重建 p/n，且逐发送端、场景、批次核对重建的状态计数与转移计数和运行器归档完全一致。重建诊断没有改动检测或估计端点。

不稳定路径中，A 的连续同态转移比例为 0，最大重复段为 1。C 的同态转移比例为 **20.39%**，最大重复段为 10。D 的比例为 **26.17%**，最大重复段为 12。C/D 每个 32 路径批次和发送端的 p 不同值数量中位数为 618，范围 587–651。n 不同值数量中位数为 992，范围 982–1000。跨批次经验熵均值为 p **9.109 bit**、n **9.808 bit**。这些是本次有限样本的描述性读数，不是密钥熵率保证。

## 适用边界与运行记录

Baldoni 的六矩阵规则先在原文 Pendubot 二维输出例子上验收，候选矩阵集合与原文六矩阵逐项相同，Table 2 的 p-ramp 数值全部复现。C 是该构造在 W5 二维发送端接口上的本地适配，不是原论文集中式端到端系统复现。原文没有规定 n 的支持集；本地适配事先固定 n∈[0,999] 均匀，p∈[1,1000] 均匀。可行集合排序采用原文展示的 Pendubot 六矩阵顺序。

split39 已消耗随机流，健康校准完成并进入首个攻击场景后，在写出任何路径文件之前因路径索引变量未定义而失败。该失败保留于 `FAILED_NAMESPACE39_RECEIPT.json`，结果不参与推断。v10 修正了索引变量，以新的 split40 锁定和运行。split30–33 仍按既有登记保留并排除，split38 在生成随机数前退出。

## 复核文件

- `BALDONI_W5_CONFIRM_V10_INDEPENDENT_AUDIT.json`：逐路径独立重算、事件配对和输入哈希。
- `BALDONI_W5_CONFIRM_V10_RECONSTRUCTED_SCHEDULE_AUDIT.csv`：重建后的 C/D 发送端、批次级 p/n 与状态转移诊断。
- `confirm_20261129_v10/`：逐路径主表、健康留出、调度摘要、锁定分析表和收据。
- `audit_baldoni_w5_confirmation_v10_artifacts.py`：独立只读审计及调度重建入口。
- `BALDONI_PENDUBOT_VERIFICATION.json` 和 `BALDONI_TABLE2_CHECK.csv`：原文二维实例验收。
````

### 融合表 T 与 common-G 归因

提交=5004167343d7da884d2bb60363cd35bb7819d0d6；路径=paper1_joint_watermark_fusion_20261126/FUSION_ATTRIBUTION_ZH.md；文本SHA-256=25b6bc7fa8120c2cdab9a07470dd2a86629bd0e131a36e99d2d37f65091cc393。

````markdown
# 强水印下的融合收益归因

在不稳定 U、节点 35 量测噪声协方差加倍的配置，节点 26 依靠 35→26 获得后两维的互补量测。固定类别表在目标报警拍取 0.8。相对 M7 当前最小合法权重，固定表在全部 1,024 条留出受扰路径上都降低了缺失块 MSE。按任务 3 冻结规则重算健康代价后，0.6 在这个配置削弱了间歇关闭拍和停止后的恢复。论文联合策略采用禁止相邻重复旋转和按链路类别、动力学冻结的权重表。匹配分数继续用于检测。

## 同路径四格与交互

主格的 512 条恒定输入路径和 512 条六开四关路径等权。表内数值直接来自任务 4 的逐路径数组，损失是两个分量平方误差之和在 [50,110) 的时间均值。每行各策略共用七边报警流，跨水印共用物理路径。最后一列保留原任务 4 登记的硬拒绝单元。[四格与诊断组直接读数](fusion_attribution/primary_cells.csv)

| 水印 | 冻结表 T | M7 最小合法权重 | 直接拒绝 q=0 |
|---|---:|---:|---:|
| 独立四态旋转 | 8.92743 | 57.55514 | 36,921.12845 |
| 禁止相邻重复 | 7.11721 | 57.49820 | 44,292.69936 |

禁重复行的 T−M7 为 −50.38099，原配对 95% 区间 [−53.29465, −47.53485]。固定 T 时，禁重复减独立旋转为 −1.81022 [−1.91805, −1.70386]。可行基线上的配对差中差为 −1.75328 [−5.12665, 1.67574]，主格数据允许正负两种交互方向。直接拒绝在两水印各自的主格分别出现 54,184 次和 57,406 次违规（独立、禁重复）。M7 是七拍数值筛查。[配对区间](task4_confirm/paired_direction_corrected.csv) · [M7 交互](task4_confirm/paired_m7_interaction.csv)

## 50.381 来自哪些路径和时段

以 M7 减 T 表示收益，路径中位数为 **34.951**，P99 为 **239.523**，范围为 **0.908 至 369.900**。收益最大的 1 条对均值贡献 0.361；最大的 11 条合计贡献 2.936，占 5.83%；最大的 52 条贡献 20.06%，最大的 103 条贡献 32.49%。其余 921 条仍贡献 67.51%。受益广度和尾部放大在这批路径中同时可见。[逐路径贡献及编号](task4_confirm/M7_PATH_CONTRIBUTIONS.csv) · [分布与累计贡献](task4_confirm/M7_PATH_DECOMPOSITION.json)

| 输入与窗口 | M7 最小合法权重 | T | M7−T |
|---|---:|---:|---:|
| 恒定，全受扰窗 | 63.200 | 8.064 | 55.136 |
| 六开四关，全受扰窗 | 51.796 | 6.170 | 45.626 |
| 六开四关，36 个活动拍 | 50.526 | 7.988 | 42.538 |
| 六开四关，24 个关闭拍 | 53.700 | 3.443 | 50.257 |
| 恒定，最终恢复 40 拍 | 16.136 | 2.364 | 13.772 |
| 六开四关，最终恢复 40 拍 | 5.774 | 2.245 | 3.528 |

主窗全部 60,204 次目标报警中，T 全部接纳 0.8；M7 最小权重有 52,024 次取 0，8,180 次取 0.8。冻结矩阵在 q=0 时有 $K_{26}[2:,:]=G_{26}[2:,:]=0$（从零起算的后两行），缺失块的齐次递推等于原不稳定动力学块，谱半径为 1.09193。q=0.8 时联合观测矩阵满秩，四维 F 的谱半径为 0.62251。两种矩阵说明连续低权重期间，误差如何失去量测校正；路径重放量化了过程噪声、污染和切换共同作用的实际差值。两条策略在同一受扰窗上都通过 M7。[分窗分布](task4_confirm/M7_PATH_PHASES.csv) · [逐拍均值](task4_confirm/M7_PATH_TIME_SERIES.csv)

下图的两条真实路径分别最接近各输入组的收益中位数。每列从上到下为目标边实际权重、节点 26 后两维平方误差、累计受扰窗收益。累计值按 60 拍归一，第 109 拍等于该路径整窗 MSE 差。阴影标出真实活动拍，只用于离线标注。[最大收益路径对照图](fusion_attribution/path_largest.png) · [作图数据](task4_confirm/M7_EXAMPLE_TRACES.csv)

![恒定和六开四关下典型路径的权重、误差与累计收益](fusion_attribution/path_median.png)

## 重算健康代价与匹配分数的决策增量

任务 3 已归档训练表、分数分位、可行掩码、回退规则和独立开发评价。其主格开发受扰窗 H−T 为 +0.23055 [0.19946, 0.26246]，恢复窗为 +0.11131 [0.10185, 0.12115]；D1−D0 的动作和两项损失差均为零。任务 4 原确认只执行 T、两种拒绝和全接纳。公开补充方案后，用已冻结的任务 3 模拟器在既有确认路径上重放 H、D0、D1，读取原报文、匹配分数与报警，拟合参数数目为零。这是训练外路径上的事后消融。20,000 次分层 bootstrap 保留同一物理路径的全部策略和端点，各区间为逐项 95% 区间。[补充方案](TASK4_SUPPLEMENTAL_ABLATION_PROTOCOL.md) · [逐配置配对表](fusion_attribution/paired.csv)

| 主格端点 | H−T 及区间 | D1−D0 及区间 |
|---|---:|---:|
| 受扰全窗 MSE | +0.23600 [0.21450, 0.25774] | 0 [0, 0] |
| 突发活动拍 MSE | −0.02386 [−0.05781, 0.01117] | 0 [0, 0] |
| 突发关闭拍 MSE | +1.15035 [1.11178, 1.19002] | 0 [0, 0] |
| 最终恢复 MSE | +0.10591 [0.09966, 0.11247] | 0 [0, 0] |
| 独立全健康路径 MSE | +0.000154 [0.000030, 0.000324] | 0 [0, 0] |
| 60 拍中动作分歧的比例 | 97.99% [97.92%, 98.05%] | 0% [0%, 0%] |

H 与 T 在主格 60,204 次目标报警上全部分歧。恒定输入 H−T 为 +0.02618，六开四关为 +0.44583，二者等权得到 +0.23600。用完整突发活动/关闭窗口计算，其加权差正好是 $0.6(-0.02386)+0.4(1.15035)$。主格 D1 和 D0 在 60,204 次报警上都选择同一动作；D1−T 与 H−T 的损失差相同。全部 12 个配置中，H−T 在其余 11 个配置的受扰 MSE 差为零。R 的六个配置中，匹配分数改变约 0.20%–0.45% 的受扰窗动作，六个攻击窗配对区间均跨零。[动作与分母](fusion_attribution/action_counts.csv) · [执行权重](fusion_attribution/alarm_weights.csv) · [路径读数](fusion_attribution/paired_paths.csv)

**读数更正。** 原汇总 `absolute.csv` 和 `paired.csv` 中受扰路径的 `health_post20` 是受扰轨迹 [20,150) 全段。主格 T 旧表的 4.509 对应这个混合窗口，独立全健康留出才给出 **2.20885**。健康指标取每配置登记的 512 条 continuous_health。原表跨两输入平均的 `attack_inactive` 包含连续输入的零占位，单独报告关闭拍必须直接读 burst。任务 3 冻结文档中另有不一致的 H−T 点估计，+0.23055 可由最终开发配对表回读。原方案与确认锁字节保留，以上数值均注明路径和窗口。[全健康与受扰的直接读数](fusion_attribution/primary_cells.csv) · [任务 3 配对表](task3_dev/paired.csv)

## 复算

安装 NumPy 2.4.6、SciPy 1.17.1，使用冻结 D1 工作树与单线程 BLAS。设 `$archive` 为含 48 个 NPZ 的目录，从本研究目录运行下列命令。绘图另需 Matplotlib。

~~~powershell
python -B readback_joint_results.py $archive
python -B analyze_task4_m7_path_decomposition.py $archive
python -B replay_frozen_fusion.py $archive --workers 3
python -B plot_fusion_paths.py
~~~

归档重建包括 48 个文件、24,576 个路径行，以及按动作历史独立重算的整批 M7 违规次数。软件重放对全部 12,288 条受扰路径和 6,144 条指定健康留出路径逐一比对已归档 T、M7 最小权重的动作与对应损失。每条路径在每种策略下各推进一次。[独立回读核验](fusion_attribution/READBACK.json) · [消融重放身份](fusion_attribution/REPLAY.json)
````

### 核心文献差异

提交=5004167343d7da884d2bb60363cd35bb7819d0d6；路径=paper1_joint_watermark_fusion_20261126/watermark_research/half_amplitude_confirm_20261130/literature/LITERATURE_DIFFERENCES_ZH.md；文本SHA-256=d13f237d2a6c5d0a44e7f4a74a950251b8aabc4459278e8f5944d0ac046db0f3。

````markdown
# A3 文献差异核读

本次比较的数学目标是固定四态字母表下的最坏两拍、未白化最小奇异值。系统类为偶数报文维数、输出闭合 HA=DH、sym(D) >= alpha I。策略对系统类共用，要求平稳、单拍边缘均匀且熵率严格为正。待论证目标为禁相邻重复规则达到 sqrt(2) alpha 的极大极小值。本表比较定理对象及量词，不比较不同论文在不同时延、误报率下的性能排名。

| 来源与核读范围 | 通信对象与编码位置 | 目标与定理量词 | 与本目标重合 | 明确差异与证据边界 |
|---|---|---|---|---|
| Zhou、Yang、Ding、Zheng、Xu，Watermarking-Based Protection Strategy Against Stealthy Integrity Attack on Distributed State Estimation，IEEE TAC 68(1), 628–635 (2023)，DOI 10.1109/TAC.2022.3171422。本轮复用既有唯一库 INTRO06 PDF 核读记录，SHA256 97d2a8e5acf8d7d6795be8249b2dbdc12240730bd22ec7a993f704d0173e597d。 | 分布式共识估计交换节点估计值；接收端由本地量测生成创新/残差。采用 M_k=lambda I+beta_k beta_k^T 类随机乘性变换及逆变换。 | 已核式(21)–(24)、Theorems 2–3、Information Leakage/Corollary 1，讨论原文模型一致攻击下残差/KL检测及攻击者统计参数和秘密实现知识。未报告本研究四态平稳策略类上的两拍最坏奇异值极大极小。 | 均使用合法编码改变攻击到接收端残差的映射，也区分秘密参数与统计知识。 | Gaussian随机乘性编码及分布分析已有，不能列为新颖性。原文估计值通信与本研究原始量测链路不同。本次未重开该PDF，使用先前记录的定向核读范围，不宣称重新审查全部证明。 |
| Baldoni、Battisti、Carli、Pascucci，On the Use of Fibonacci Sequences for Detecting Injection Attacks in Cyber Physical Systems，IEEE Access 9, 41787–41798 (2021)，DOI 10.1109/ACCESS.2021.3065228。本次读取Zotero 12页PDF，SHA256 1efbcc5536b451bfc705baeaf7d552c5372ef4ead65ac76ad6510002baf139b2。 | 传感器测量输出在通信链路上乘签名置换矩阵，监控端逆变换后以Kalman残差加权能量 sk 做chi-square检测。按攻击输出方向筛选可行码本，再用p-Fibonacci序列按码本大小索引。 | PDF第4页式(1)–(4)给LTI模型、观测器和残差。第5页式(8)–(10)给量测注入、签名置换与p-Fibonacci递推。第6–7页式(11)–(13)分析原点移动与ramp。攻击者假设知系统、观察输入输出，并可能逐拍识别已用矩阵，论文分析其获知码本排序及p、n的时长。第9页Pendubot例中p每5拍更新、n逐拍抽样，码本大小6。第10页Discussion/Table 3比较所提调度、最佳固定矩阵与理想逐时选矩阵。 | 同样逐拍编码物理输出，报警信号依赖密钥和系统动力学。 | 目标是特定攻击者知识下的Fibonacci索引与加权残差报警时刻，不是对全部D及所有正熵平稳四态策略优化未白化两拍sigma_min。Pendubot二维实验不等于本系统类定理。签名置换、时变Fibonacci调度及残差检测已经存在，不能泛称首次时变正交水印。 |
| Gallo、Anand、Teixeira、Ferrari，Switching multiplicative watermark design against covert attacks，Automatica 177, 112301 (2025)，DOI 10.1016/j.automatica.2025.112301。本次核读Zotero保存的7页出版社版PDF，SHA256 9cf67495c0cdf663349294e7d90bc6820f85d4f1dfa2ceae9631689b4ab1b988。 | CPS不安全双向通信间插入动态乘性滤波器对 W,Q 与 G,H，逆滤波恢复标称信号。水印参数分段常数，切换后更新。 | PDF第3页Definition 2.4、Problem 1、式(9)–(12)对匹配系统参数的covert attacker施加攻击输入能量与残差能量约束，优化闭环性能AEC-OOG。第4页Lemma 3.1、Theorem 3.2与Algorithm 1固定部分矩阵并枚举受限对角A_sigma网格。第5页Theorem 3.3讨论参数随机化。 | 同时关注密钥、残差检测与下游损害。 | 既有动态乘性滤波器和最坏性能损害设计不是本研究目标；有界covert攻击下闭环l2输出增益不同于系统类共同策略下未白化两拍奇异值。 |
| Ji、Li、Li、Ding、Yang，A time-varying orthogonal projection system-based approach for attack detection in uncertain CPSs，Automatica 190, 113094 (2026-08)，DOI 10.1016/j.automatica.2026.113094。本次核对出版社公开文章预览的摘要和Introduction贡献列表，未取得全文。 | 公开摘要称采用时变正交投影，物理层通过反向计算获得latent variable并传到网络层，用有限区间输入输出重构残差检测攻击。 | 摘要描述模型不确定、由gap metric驱动的自适应阈值，以及periodic、on-demand、moving-window三种处理方式。未获得可核的公式号、定理量词或页码。 | 与本研究在时变正交变换、有限窗残差和攻击检测主题直接相邻。 | 证据不足以确定其投影是否等价 R_b D-D R_a，亦不足以判断是否包含本极大极小值。正文应列为待全文核读的直接近邻，不能声称已排重。 |

## 可发表主张的边界

本轮候选贡献的准确表述是：对固定四态字母表和整类系统共用的平稳策略，在偶数维闭合输出系统类 sym(D)>=alpha I 上，禁重复以正熵率实现最坏两拍未白化奇异值的极大极小值 sqrt(2) alpha。Zhou、Baldoni、Gallo已经覆盖随机乘性残差检测、签名置换/Fibonacci调度、动态逆滤波及最坏covert损害设计等相邻机制，不能据此声称这些设计思想原创。

Ji等工作使用时变正交投影和有限窗残差，概念上可能与更一般的有限窗理论交叠。公开摘要不足以进行公式/定理排重，因此第一篇的主张宜限定在本次极大极小量词和明确的系统类，且继续标记该来源的全文对照待完成。

该表只对四篇指定工作的可核证部分进行对象对照，不是全领域查新结论，也不比较性能数字。

## 来源定位

- Zhou：印刷页628–635。使用的定向核读范围为PDF页1–6、式(21)–(24)、Theorems 2–3及Information Leakage段。具体版本与哈希见 LITERATURE_SOURCES.json。本次复用前序核读，未重开全文。
- Baldoni：Zotero本机PDF第4页式(1)–(4)，第5页式(8)–(10)，第6–7页式(11)–(13)，第9页Pendubot实验，第10页Discussion/Table 3。
- Gallo：Zotero本机出版社PDF第2–5页；重点PDF第3页Definition 2.4/Problem 1/式(9)–(12)，第4页Lemma 3.1/Theorem 3.2/Algorithm 1，第5页Theorem 3.3。
- Ji：ScienceDirect公开预览的摘要与Introduction贡献段，以及Crossref出版社元数据。具体公式、定理页码未知。
````

