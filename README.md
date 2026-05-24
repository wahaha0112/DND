# DND 论文核心复现

本仓库是对论文 **DND: Deep Learning-Based Directed Network Disintegrator** 的核心复现工程。当前目标是复现论文在合成有向网络上的主要流程：训练 DND、拆解网络、比较 baseline、计算 LSCC 曲线面积，并生成 Fig.4 / Fig.5 风格的结果图。

> 当前复现不是作者官方代码。论文没有公开完整实现细节，因此本仓库以“核心流程可运行、趋势可分析”为目标，不保证数值与论文完全一致。

## 已实现内容

- 三类合成有向网络生成：
  - ER：Erdos-Renyi 随机有向网络
  - SBM：随机块模型有向网络
  - SPL：静态幂律有向网络近似实现
- DND 模型：
  - DGL + PyTorch 实现的 4 层 GAT
  - 结构参数参考论文 Table I
  - 输出每个节点属于拆解集的概率
- 训练标签：
  - 默认使用贪心 LSCC 边际下降生成近似标签
  - 保留小图 exhaustive 标签校验入口
- baseline：
  - `R-ID`
  - `R-OD`
  - `R-SD`
  - `PageRank`
  - modified `CoreHD`
- 指标与结果：
  - 相对 LSCC 曲线
  - 曲线下面积 `R`
  - 删除节点数
  - 运行时间
  - Fig.4 / Fig.5 风格图
  - Markdown 实验报告

## 目录结构

```text
dnd_repro/
  baselines.py      # baseline 拆解方法
  config.py         # 论文超参数配置
  eval.py           # 评估入口
  experiment.py     # 实验编排入口
  features.py       # 节点特征
  graphs.py         # 合成图生成
  labels.py         # 训练标签生成
  metrics.py        # LSCC 和 R 指标
  model.py          # DND GAT 模型
  plot.py           # 绘图
  report.py         # 中文/Markdown 报告
  train.py          # 训练入口
outputs/
  checkpoints/      # 已训练模型
  figures/          # 图表和实验报告
  metrics/          # 已完成实验 CSV
tests/              # 单元测试
```

## 环境

推荐使用 `AGENTS.md` 中记录的远端 Docker 环境：

```bash
source /root/anaconda3/etc/profile.d/conda.sh
conda activate liresolver
cd /workspace/dnd-repro
```

远端已验证依赖：

- Python 3.10
- PyTorch 2.1.0 + CUDA 11.8
- DGL 1.1.2 + CUDA 11.8
- NetworkX
- NumPy
- Pandas
- Matplotlib
- pytest

## 快速运行

训练一个 ER 族 DND 模型：

```bash
python -m dnd_repro.train --family er --target-size 1k
```

评估 ER 1K 单实例：

```bash
python -m dnd_repro.eval \
  --family er \
  --sizes 1000 \
  --instances 1 \
  --methods dnd corehd r-id r-od r-sd pagerank
```

生成图表：

```bash
python -m dnd_repro.plot --input outputs/metrics
python -m dnd_repro.report --input outputs/metrics --output outputs/figures/synthetic_report.md
```

一键编排实验：

```bash
python -m dnd_repro.experiment \
  --families er sbm spl \
  --sizes 1000 \
  --instances 1
```

大图建议使用批量近似模式：

```bash
python -m dnd_repro.experiment \
  --families er sbm spl \
  --sizes 10000 100000 \
  --instances 1 \
  --append \
  --no-train \
  --batch-size 5000 \
  --betweenness-k 0 \
  --no-pagerank-feature
```

## 当前已完成结果

当前已经完成并保存的结果位于：

- `outputs/metrics/*.csv`
- `outputs/figures/fig4_synthetic_r.png`
- `outputs/figures/fig5_runtime.png`
- `outputs/figures/synthetic_report.md`
- `outputs/checkpoints/*.pt`

已完成的主要实验：

- `ER / SBM / SPL` 的 1K 单实例精确评估
- `ER 10K` 单实例批量评估
- `ER 100K` 单实例批量评估，不含 PageRank baseline
- `SBM 100K` 单实例批量评估，不含 PageRank baseline

当前结果摘要：

| 网络 | 规模 | DND R | DND 时间 | 当前最佳 R | 说明 |
| --- | ---: | ---: | ---: | --- | --- |
| ER | 1K | 295.169 | 2.031s | CoreHD 279.972 | DND 优于 PageRank/R-ID/R-OD，弱于 CoreHD/R-SD |
| ER | 10K | 2894.600 | 0.741s | R-SD 2852.950 | 批量近似评估 |
| ER | 100K | 28847.050 | 11.743s | CoreHD 27583.800 | 批量近似评估 |
| SBM | 1K | 447.442 | 3.794s | CoreHD 428.094 | DND 效果弱于多数 baseline |
| SBM | 100K | 45192.475 | 24.490s | R-SD 43232.575 | 批量近似评估 |
| SPL | 1K | 90.481 | 1.346s | CoreHD 49.613 | 当前 SPL 复现效果较弱 |

## 与论文趋势的对齐情况

目前只能说 **部分趋势一致**：

- ER 上 DND 的效果大致接近论文趋势：弱于 CoreHD，优于或接近部分局部方法。
- SBM/SPL 上 DND 的效果还没有达到论文表现。
- 若把特征计算也计入运行时间，DND 不一定总是最快；论文中的时间口径可能更偏向模型预测和拆解阶段。

造成差异的可能原因：

- 本复现使用贪心近似标签，而论文使用 exhaustive 方法构造最小拆解集标签。
- SPL 生成器是近似实现，和 igraph Static Power Law 不完全一致。
- 大图为了可运行，部分实验禁用了 PageRank / betweenness 输入特征。
- 当前多数结果是单实例，不是论文的 10 实例平均。

## 测试

远端环境已通过：

```bash
python -m pytest -q
```

当前测试结果：

```text
9 passed
```

## 后续工作

- 优化 SPL 100K 图生成器并补齐 SPL 100K 实验。
- 补齐 SBM 10K 和 SPL 10K。
- 单独评估大规模 PageRank baseline。
- 改进训练标签生成，使其更接近论文 exhaustive 标签。
- 跑满 `3 类网络 × 3 个规模 × 10 个实例` 的平均结果。
- 扩展真实网络实验 Fig.7。
