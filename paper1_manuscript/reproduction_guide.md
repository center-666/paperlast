# 复现指南

## 工程与环境

母本为 main_2_3_7.pdf，基线提交为 132c169b6b74da4e0406b0d555a88f815665b795。工作分支是 jfi-review-20261210。当前 LaTeX 主文件为 main.tex，修订稿输出为 main_2_3_8.pdf。

计算依赖为 Python 3.15.2、NumPy 2.5.5、SciPy 1.18.1、mpmath 1.3.0、Matplotlib 3.10.8。使用 uv 固定环境。LaTeX 使用 MiKTeX 的 pdfLaTeX 与 BibTeX，Elsevier 类和 bst 已随工程保存。C 评分核第一次运行由 Visual Studio 编译，之后读系统临时目录缓存。

原后端还读取同仓库的两棵独立工作树。所需后端提交为 b5d2bb9db633dc30a607a493ff4964fc30b9f5c3，分析提交为 ef601ced7e99b236c7a35cef38820216e16e7c65。本机目录分别为 D:/paperlast-w5-frozen-b5d2bb9 和 D:/paperlast-receiver-aware-schedule。脚本使用这些绝对路径。在其他机器上重跑需要建立对应工作树或统一调整路径，并记录新协议。

增益表为后端的 paper1_common_g50_gain_acceptance_20261121/gain_table.json，SHA-256 57108c5f23138d5621138e4060e118144d34088b70bce1d9d3fc4a2914cd224e。表内说明其来源是新设计的 nominal aggregate-MMSE 增益。当前实验和稳定性核查使用同一表。

## 输出目录

| 目录 | 数据角色 |
|---|---|
| results/unified_half_amplitude_20261208 | 原八编码、unprotected、校准/验证、六攻击场景的逐试验数组 |
| results/final_phase_trials_20261208 | 旧共初相周期臂及真实 IID 最大误差轨迹选择 |
| results/sender_independent_phase | 本轮每发送端独立周期初相臂 |
| results/innovation_saturation_review | 最终创新饱和校准、半径选择、独立验证与攻击结果 |
| review_audit_20261210 | 新几何、权重、创新检测器、幅值、缺包诊断及统计区间 |
| review_audit_20261210/archival_sources | 引用到的旧方向试验及四维/停止边界源文件快照 |

旧 innovation_saturation_*_vN 等目录是开发残留，分析和交付使用 innovation_saturation_review。正式 runner 的源文件哈希与该目录内协议一致。当前脚本在已存在结果目录的协议不一致时拒绝覆盖。

## 实验命令

在 paper1_manuscript 目录打开 PowerShell。下面的变量只用作命令参数数组。

~~~powershell
$revisionPython = @('run','--python','3.15','--with','numpy==2.5.5','--with','scipy==1.18.1','--with','mpmath==1.3.0')
uv @revisionPython python scripts/audit_switching_stability.py
uv @revisionPython python scripts/audit_nonclosed_window_example.py
uv @revisionPython python scripts/review_information_design.py
uv @revisionPython python scripts/run_periodic_sender_phase_benchmark.py --workers 6 --output results/sender_independent_phase
uv @revisionPython python scripts/run_innovation_saturation_benchmark.py --workers 6 --output results/innovation_saturation_review
uv @revisionPython python scripts/review_detector_controls.py
uv @revisionPython python scripts/review_geometry_trials.py
uv @revisionPython python scripts/review_amplitude_trials.py
uv @revisionPython python scripts/review_missing_windows.py
uv @revisionPython python scripts/analyze_review_benchmarks.py --replicates 20000
uv @revisionPython python scripts/review_statistical_summary.py
uv @revisionPython python scripts/profile_glrt_runtime.py --repetitions 1000
~~~

主配置位于 results/unified_half_amplitude_20261208/PROTOCOL.json。物理噪声、Markov抽样及外部编码使用不同随机流。population 0、1、2分别为校准、验证、攻击。物理种子为 [20261207,904631,1,0,scene,population,batch,0]，每batch 32次。当前周期初相额外尾码为7。所有方法仍共享物理状态与噪声。

固定权重与Fibonacci创新检测分别使用6,144攻击、8,192校准及8,192验证试验。新几何每种t和方法各用4,096校准、验证与攻击试验，八方向共享噪声。幅值和缺包诊断使用主基准每场景前256次，共1,536次。幅值主尺度先与原逐试验报警交叉核对。缺包诊断仍在8,192校准和8,192验证试验上独立标定，只导出检测指标。

## 图表和稿件

~~~powershell
uv @revisionPython --with matplotlib==3.10.8 python scripts/integrate_sender_phase_periodic.py
powershell -NoProfile -ExecutionPolicy Bypass -File build_review.ps1
uv @revisionPython python scripts/audit_review_manuscript.py
~~~

当前生成器从保存的实际数组写 Table 1、Table 2、Fig. 4和Fig. 5。Fig. 5显示原九估计器，用独立发送端相位替换周期臂；Table 2另增加创新饱和行。Fig. 1–3及Fig. 6沿用母本图稿。

build_review.ps1只编译当前正文与图表，输出新的jobname。旧build_main_2_3.ps1会运行旧共相位生成器，属于母本入口。当前审稿修订应使用本指南的入口。

## 在线及离线开销

实际C实现缓存单链路的6/7/8包启动与完整窗几何，共6,816字节，在实际到达键序列上构造至多8个候选子空间。无需在线枚举全部8,748个无重复键字；全枚举只供离线证书。

本机1000次调用中，单链路145个决策的批量调用中位约0.163毫秒，约1.124微秒/决策，p95批量约0.224毫秒。四套单链路几何预计算中位约1.862毫秒。该时间是批量评分的摊销计算时间，排除首次C编译、网络与绘图，尚未测量真实串流端到端时延。CPU和计时范围见 [计时记录](review_audit_20261210/glrt_runtime_profile.json)。

## 复现范围

归档结果可以直接重新统计、生成图表和编译。完整仿真重跑需要上述两工作树和C工具链。Zhou、Ding、Ji全文及完整算法接口仍为文献和直接竞争比较的待办资源。文献PDF供本机核读，提交记录保留其来源、范围与哈希。
