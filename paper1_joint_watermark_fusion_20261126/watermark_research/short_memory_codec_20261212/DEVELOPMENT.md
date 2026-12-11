# 开发和维护记录

## 运行前提

本目录为可独立运行的研究副本，冻结数组和 W5 C 内核源码都在 `inputs/`。Python 环境使用 NumPy 2.4.6、SciPy 1.17.1。Windows 首次运行 W5 评分需要 Visual Studio C++ x64 构建工具及 `vswhere.exe`，Linux 需要 C 编译器。编译产物位于系统临时目录。未安装时请在 D 盘新建虚拟环境并安装 NumPy、SciPy。

运行中先进入本目录。下面每条命令各自覆盖对应 CSV 或 NPY 结果，建议在副本执行。随机种子、路径数、场景和参数由 `protocol.json` 固定。`screen.py` 的角色数据按物理路径配对，读取和汇总的脚本优先读取新生成的 CSV，若不存在则读取归档的 `.csv.gz`。

```powershell
python verify.py
python screen.py calibrate
python screen.py healthy
python screen.py exact
python screen.py jitter10
python readout.py
python legacy.py --calibrated150
python legacy_readout.py
```

`legacy.py --calibrated150` 重新生成 150 拍训练范围及门限，再运行 128 条原始攻击路径和 1,024 条健康路径。`legacy.py` 不带参数会运行早期的短时域门限与外推范围诊断，对应 `original60_paths.csv.gz`。该早期结果的 150 拍误报预算未重新校准，供追溯使用。

## 文件索引

| 文件 | 内容 |
| --- | --- |
| `README.md` | 本轮结论、表格、假设和证据边界 |
| `protocol.json` | 种子、场景、样本数、门控和资源协议 |
| `codec.py` | 因果发送、接收、量化、单包丢失以及接收节点本地门控 |
| `screen.py` | 90 拍校准、路径生成、冻结估计器重放和指标 |
| `legacy.py` | 原始 60 拍攻击在 150 拍上的完整时域诊断 |
| `frozen.py`、`scanner.py`、`w5_reference.py` | W5 冻结模型、完整窗和单缺包评分及方向恢复 |
| `verify.py`、`verification.json` | 代数、因果、丢包和全网络估计器一致性检查 |
| `readout.py`、`legacy_readout.py` | 路径配对汇总、场景内自助区间及 Wilson 区间 |
| `summary.csv`、`paired_contrasts.csv`、`phase_means.csv`、`phase_contrasts.csv`、`healthy_fwer.csv` | 90 拍筛选汇总 |
| `full150_summary.csv`、`full150_paired_contrasts.csv`、`full150_healthy_fwer.csv` | 原始长攻击汇总 |
| `*_paths.csv.gz` | 每条物理路径、方法、格式和丢包率的原始指标 |
| `*guard_thresholds.csv`、`*guard_calibration.csv.gz` | 校准顺序统计阈值和逐健康路径最大分数 |
| `rails.npy`、`full150_rails.npy` | 在评价前由独立健康路径拟合的逐拍共同量化范围 |
| `inputs/frozen_arrays.npz` | 冻结状态、量测、网络、共 G 增益、W5 水印和攻击参数 |
| `inputs/original60.npy` | 从哈希锁定原源码提取的六条边 60 拍攻击，150 拍中其余时间为零 |
| `inputs/w5_thresholds.csv`、`inputs/projection.c` | 前轮冻结 W5 阈值及评分内核 |
| `provenance.json`、`SHA256SUMS.txt` | 冻结来源、数组身份和本目录各文件的完整性散列 |
| `package.py`、`package_verification.json` | 打包入口及 CRC、逐成员 SHA-256 核验口径 |
| `initial_probe/` | 早期时间差门控原型、阈值和路径数据，供审计开发过程 |

`inputs_meta.py` 用于在有原 Git 仓库的环境中重建部分来源记录。运行环境以 `provenance.json` 中的 commit 和哈希为准，输入已经包含在本目录。

## 开发决策

1. 先逐拍检查公式，块首保留编码参考而停止融合，缺包按物理时间处理。
2. 早期时间差门控在部分边界场景产生较大停止冲击。随后加入可因果计算的可信本地量测一致性门控，同时加入 identity 和二态对照。二态门控使用当前与上一拍本地观测来匹配其解码量测。
3. 无缩放码字在不稳定模型中幅值快速增长。为检查相同公共量化资源下的结果，保留 `c=1` 资源诊断并采用 `c=1/B` 作为两种主候选。该选择在开发集内作出。
4. 原始 60 拍攻击先用 90 拍范围和阈值外推做诊断，后来为 150 拍单独重建量化范围及健康门限。正式报告以 `full150_*` 为准。
5. 保存全部逐路径数据和所有场景结果。对每个场景整条路径配对重采样，6 条边和 5 个接收节点共同保留，不将边当成独立样本。

浮点 W5 保留其原报警、保护和标量恢复流程。量化 W5 沿用冻结浮点门限，原始长时域量化健康误报为 100%，因此仅为部署参照。局部一致性门控依赖可信的接收节点量测和可逆本地量测矩阵，其假设应在后续工作中明确。误差定义、窗口、方向和样本数以 `README.md` 和 `protocol.json` 为准。

## 数据完整性

大型逐路径 CSV 和健康校准 CSV 用 gzip 无损压缩，文本内容可用常见解压工具或 Python 的 `gzip` 读取。`SHA256SUMS.txt` 记录本目录除其自身之外的逐文件哈希。不要删除原始路径和输入再只保留汇总表。新增实验时应使用新目录和种子，更新协议、运行记录、散列及归档索引。
