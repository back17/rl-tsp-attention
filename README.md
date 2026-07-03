[README.md](https://github.com/user-attachments/files/29640789/README.md)
# Reinforcement Learning for TSP

一个使用强化学习求解旅行商问题（Traveling Salesman Problem, TSP）的实验项目。项目实现了一个基于注意力机制的策略网络，通过 REINFORCE 训练模型逐步构造 TSP 路径，并将结果与最近邻贪心算法、2-opt 局部搜索方法进行对比。

This repository is a compact reinforcement learning experiment for Euclidean TSP. It trains an attention-based policy network with REINFORCE and compares it with nearest-neighbor and 2-opt baselines.

## 项目想解决什么问题

旅行商问题要求在给定多个城市坐标的情况下，找到一条访问每个城市一次并回到起点的最短路径。TSP 是经典组合优化问题，随着城市数量增加，穷举搜索会迅速变得不可行。

这个项目关注一个问题：强化学习模型能否学习一种构造路径的策略，使它在随机生成的 TSP 实例上给出较短的路线。

项目不是追求工业级最优 TSP 求解器，而是用于学习和展示：

- 如何把 TSP 表达成强化学习环境。
- 如何用策略网络一步一步选择下一个城市。
- 如何使用 REINFORCE 训练路径构造策略。
- 如何用传统启发式算法作为对照基线。

## 方法概览

默认实验对象是二维欧式 TSP：每个城市是 `[0, 1] x [0, 1]` 平面上的随机点。

训练流程如下：

1. 随机生成一批 TSP 实例。
2. 从城市 `0` 出发，策略网络根据当前城市和已访问城市集合选择下一个城市。
3. 路径完成后，根据总路径长度计算回报，路径越短回报越高。
4. 使用 REINFORCE 更新策略网络。
5. 使用当前策略的贪婪解码结果作为 baseline，降低训练方差。
6. 训练完成后，与最近邻贪心、2-opt、RL + 2-opt 进行对比。

## 项目特点

- 使用 PyTorch 实现注意力策略网络。
- 提供一个简洁的 TSP 强化学习环境。
- 支持随机 TSP 实例生成。
- 实现最近邻贪心算法和 2-opt 局部搜索算法。
- 提供训练、评估和路径可视化脚本。
- 生成模型、训练曲线、对比结果 CSV 和路线图。

## 项目结构

```text
.
├── attention_policy.py       # 基于注意力机制的策略网络
├── tsp_env.py                # TSP 强化学习环境
├── train_attention.py        # 训练脚本：REINFORCE + greedy rollout baseline
├── eval_attention.py         # 评估脚本：对比 Greedy、2-opt、RL、RL + 2-opt
├── LOOK.py                   # 绘制路线对比图
├── utils.py                  # 随机实例生成、距离矩阵、最近邻、2-opt、指标函数
├── requirements.txt          # Python 依赖
├── LICENSE                   # 开源许可证
└── results/                  # 训练输出目录，默认不提交到 Git
```

## 环境要求

建议使用 Python 3.9 或更高版本。

主要依赖：

- PyTorch
- NumPy
- pandas
- matplotlib
- tqdm

安装依赖：

```bash
pip install -r requirements.txt
```

如果 PyTorch 安装失败，或者你需要 CUDA 版本的 PyTorch，建议先根据自己的系统环境从 PyTorch 官网安装对应版本，然后再安装其他依赖：

```bash
pip install numpy pandas matplotlib tqdm
```

## 快速开始

克隆仓库后进入项目目录：

```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
```

创建虚拟环境：

```bash
python -m venv .venv
```

Windows 激活方式：

```bash
.venv\Scripts\activate
```

macOS 或 Linux 激活方式：

```bash
source .venv/bin/activate
```

安装依赖：

```bash
pip install -r requirements.txt
```

训练默认的 TSP-20 模型：

```bash
python train_attention.py
```

评估训练后的模型：

```bash
python eval_attention.py
```

生成路线对比图：

```bash
python LOOK.py
```

## 输出文件

运行脚本后，项目会在 `results/` 目录下生成文件，例如：

```text
results/
├── attention_tsp20.pth          # 训练得到的模型参数
├── attention_curve_20.png       # 训练曲线
├── attention_comparison.csv     # 不同算法的评估对比
└── route_comparison.png         # 路线可视化对比图
```

`results/` 默认被 `.gitignore` 忽略，因为这些文件可以重新训练或重新评估生成。

## 评估方法说明

评估脚本会比较以下几种方法：

- `Greedy`：最近邻贪心算法。
- `2opt`：以最近邻结果为初始解进行 2-opt 局部优化。
- `RL`：强化学习策略网络的贪婪解码结果。
- `RL+2opt`：先用 RL 生成初始路径，再进行 2-opt 局部优化。

CSV 中的 `Gap_vs_2opt%` 表示相对于最近邻初始化的 `2-opt` 结果的差距。这里的 `2-opt` 不是数学意义上的全局最优解，因此该指标不能解释为 optimality gap。如果需要真正的最优差距，需要使用精确 TSP 求解器或带有已知最优解的 benchmark 数据集。

## 默认实验配置

`train_attention.py` 中默认配置为：

```python
n_cities = 20
n_episodes = 500
batch_size = 32
embed_dim = 64
hidden_dim = 128
lr = 1e-3
seed = 42
```

你可以在 `train_attention()` 调用处修改这些参数，例如增加城市数量、训练轮数或网络维度。

## 适合谁阅读这个项目

这个仓库适合以下读者：

- 想了解强化学习如何应用在组合优化问题上的同学。
- 想学习 REINFORCE 基本训练流程的人。
- 想把 TSP 建模成序列决策问题的人。
- 正在做课程设计、论文实验或算法可视化展示的人。
- 想比较学习型方法和传统启发式方法差异的人。

## 局限性与改进方向

当前项目是一个轻量实验版本，还有很多可以扩展的方向：

- 增加更多城市规模，例如 TSP-50、TSP-100。
- 使用更完整的 Attention Model 或 Pointer Network。
- 引入 beam search、采样解码等更强的推理策略。
- 使用 OR-Tools、Concorde 或 TSPLIB benchmark 做更严谨的对比。
- 增加单元测试和更完整的实验配置管理。
- 支持命令行参数，而不是直接修改脚本内部参数。

## License

This project is released under the MIT License. See [LICENSE](LICENSE) for details.
