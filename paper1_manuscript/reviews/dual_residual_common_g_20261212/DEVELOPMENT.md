# 开发与复算记录

## 固定来源

原项目位于 `D:\paperlast-manuscript-control-refinement`，当前分支 `jfi-review-20261210`，实验起点 `46b15c6`。原基准与缓存引用以下 D 盘目录。

- `D:\paperlast-manuscript-control-refinement\paper1_manuscript`，含原稿、`scripts/run_unified_benchmark.py`、原校准及 768 条原路径的可重建种子和基线记录。
- `D:\paperlast-w5-frozen-b5d2bb9`，含原 50 节点配置、共 G 增益表、时间 GLRT 及 C 评分内核。
- `D:\paperlast-receiver-aware-schedule`，含原四态密钥抽样代码。

`SOURCE_INDEX.json` 保存 25 份实际加载或必要源文件的原路径和散列，`platform_sources/` 保存对应快照。`inputs/original_platform.npz` 保存系统矩阵、全部 64 个门控模式的增益表、时间评分算子、三种原攻击波形及空间矩阵。源码快照按散列前缀命名，可根据索引恢复其原目录层次。完整端到端重跑使用上述原项目目录及原 `results/main13/FILE_SHA256.json` 和 `results/weighted_045_main13/` 档案。复制本目录后需要同步或按索引恢复这些路径。

本次 Python 为 3.11，NumPy 2.4.6、SciPy 1.17.1，绘图使用 Matplotlib 3.11.2。Windows 首次加载时间评分 C 内核需要 Visual Studio x64 C++ 构建工具和 `vswhere.exe`。内核编译产物缓存于系统临时目录。每个工作进程将 BLAS 线程限制为 1。

## 文件

| 路径 | 内容 |
| --- | --- |
| `DECISION.md` | 一页去留、核心区间、强参照及边界 |
| `README.md` | 完整方法、结果、样本与统计口径 |
| `detectors.py` | 一般空间残差、联合归一化、共享过程噪声完整历史 GLRT |
| `experiment_platform.py` | 原路径生成、四态及二态密钥、原硬门控和五接收器真实递推 |
| `baseline_check.py`、`BASELINE_CHECK.json` | 768 条原轨迹逐值对照原报警、原 50 节点状态、已有 MSE 和 80 项指纹 |
| `audit.py`、`ALGEBRA_AND_CAUSALITY.json` | 一般矩形空间残差、原始联合协方差、直接剖面似然、未来输入因果性 |
| `DEVELOPMENT_PROTOCOL.json` | 开发轨迹与口径 |
| `CONFIRMATION_PROTOCOL.json` | 确认运行前锁定的样本、种子、规则与源码散列 |
| `run.py` | 按整条健康路径联合校准及四组配对重放 |
| `summarize.py` | 整条物理路径的分层配对抽样、健康与门控统计 |
| `witnesses.py`、`plot.py` | 固定规则的正负路径、原 50 节点复算及可导出图 |
| `verify.py` | 指纹、阈值、汇总与源码只读核验 |
| `development/`、`confirmation/` | 全部校准最大值、健康/攻击逐路径及逐拍状态差、门控、汇总与判断 |
| `confirmation/witnesses/` | 六个已选正负路径的四组状态、门控、评分及观测 |
| `SOURCE_INDEX.json`、`inputs/`、`platform_sources/` | 原模型、增益、攻击和依赖代码来源快照 |
| `ANALYSIS_SOURCES.json` | 最终汇总、验证、选轨、作图和打包源码散列 |

每个攻击 `scene_*.npz` 中，`mse` 的形状为路径×四方法×150，`masks` 为同形状的六位门控。`state_difference` 和 `update_difference` 记录四态双残差相对四态时间的逐拍五节点状态及实际更新差。`weighted_space`、`weighted_time` 保留候选各分支六边逐时刻分数。健康文件保留同样的门控和 MSE。`gate_updates.csv.gz` 给出逐边二进制门控差，`trials.csv` 给出各路径全部窗口指标。

## 本机复算

先进入本目录。原目录输出会被对应命令覆盖，检查时可在原项目中复制本研究目录后运行。`baseline_check.py`、`audit.py`、`run.py` 是计算入口，`verify.py` 为只读汇总核验。确认任务校验预先冻结的核心源码散列，若更改源码须使用新协议和新种子。

```powershell
python baseline_check.py
python audit.py
python run.py development
python summarize.py development
python run.py confirmation
python summarize.py confirmation
python witnesses.py
python plot.py
python verify.py
```

`run.py` 使用四个进程。`confirmation/` 已保存新物理种子的完整 6,144 条攻击路径结果和 8,192 条健康路径结果，旧 6,144 条只用于历史对照。运行 `export_sources.py` 会重新从当前绝对源路径导出依赖快照，不应在来源尚未核对时覆盖既有 `inputs/` 与索引。

## 统计与证据

在路径内部先对六边或五接收器平均，再在六个场景内按整条路径配对抽样 10,000 次。健康留出使用精确二项置信区间。三个主要和关键窗口的均值变化、样本 95/99 分位及最坏样本均保留。`witness_selection.json` 的展示轨迹是按真实误差选取的事后诊断，真实误差没有进入任何在线检测器。

本轮没有对原稿或冻结结果进行编辑。开发使用的阈值、算法及正负结果完整保留。确认规则不依赖确认结果调参。对被动历史基线，startup 时本地首拍可用属于实现细节，报告中已注明。误报目标是校准目标，有限健康样本的实际点估计与区间单列，两个参照的确认点估计高于 5%。

## 归档维护

本目录下 `SHA256SUMS.txt` 记录发布文件的逐项 SHA-256。增量 ZIP 在 `D:\wenxian\paper1`，与此前压缩包分开。发布前从远端复取分支后，应依据清单比较远端对象、本地文件和 ZIP 成员字节。源码快照、原始轨迹级数据、确认协议与负结果均应一并保留。
