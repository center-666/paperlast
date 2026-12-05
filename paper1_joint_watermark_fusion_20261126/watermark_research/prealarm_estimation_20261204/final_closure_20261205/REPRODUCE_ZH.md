# W5 封笔实验运行说明

本目录与接收端/发送端代码相分离，只读调用研究树和冻结 W5 后端。核心规则与路径根记录于 [FINAL_CLOSURE_RECEIPT.json](FINAL_CLOSURE_RECEIPT.json) 和既有 [独立确认锁](../directional_confirmation_20261205/locked_inputs.json)。码本随机路径复用该锁中六格 512 条配对物理路径；丢包用随机根附加 domain 5；单链路 C 阶梯另用固定根 [20261205,91,731]。Bootstrap 根写在各 readout 脚本中。

## 重算顺序

在本目录使用已安装 W5 依赖的 zx 环境运行：

~~~powershell
& "$env:_CONDA_ROOT/envs/zx/python.exe" -B geometry.py
& "$env:_CONDA_ROOT/envs/zx/python.exe" -B synthetic_ladder_c.py
& "$env:_CONDA_ROOT/envs/zx/python.exe" -B codebook_paths.py
& "$env:_CONDA_ROOT/envs/zx/python.exe" -B readout.py
& "$env:_CONDA_ROOT/envs/zx/python.exe" -B codebook_modelmatched_paths.py
& "$env:_CONDA_ROOT/envs/zx/python.exe" -B readout_modelmatched.py
& "$env:_CONDA_ROOT/envs/zx/python.exe" -B periodic.py
& "$env:_CONDA_ROOT/envs/zx/python.exe" -B unwatermarked_gate.py
& "$env:_CONDA_ROOT/envs/zx/python.exe" -B dropout.py
& "$env:_CONDA_ROOT/envs/zx/python.exe" -B sensitivity.py
& "$env:_CONDA_ROOT/envs/zx/python.exe" -B plot_sensitivity.py
& "$env:_CONDA_ROOT/envs/zx/python.exe" -B final_readout.py
& "$env:_CONDA_ROOT/envs/zx/python.exe" -B arm_means.py
& "$env:_CONDA_ROOT/envs/zx/python.exe" -B make_receipt.py
~~~

首次运行需 NumPy、SciPy、Matplotlib、Git 和 W5 原生评分核所需的 MSVC。逐路径数组和聚合表均留在当前目录。所有随机比较的配对键、噪声与场景由锁定路径根生成。

## 关键评估口径

- 码本主比较对两臂使用相同编码域初值攻击参数，形成各自模型匹配扰动。另一套码本脚本固定轴向臂的解码物理扰动，用于单独报告模板失配下的结果。
- 丢包占据原始报文序号。缺失报文不触发融合，窗口缺一个样本时该链路当拍暂不评分，连续完整窗口恢复后重新评分。序号映射始终使用原 k。
- 周期已知攻击者能获知固定周期及当前确定性矩阵，并做逆编码。Markov 臂仍为未知当前密钥的比较场景。
- 无水印 NIS 的协方差和 5.991 阈值仅用 256 条既有开发健康路径筛选。新确认健康路径只用于配对评估。
- 量测噪声倍率只缩放独立量测噪声协方差，过程噪声、common-G 增益和检测阈值固定。
