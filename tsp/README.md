# Reinforcement Learning for TSP

This repository contains a compact reinforcement learning experiment for the Euclidean Traveling Salesman Problem (TSP). It trains a simplified attention-based policy with REINFORCE, compares it with nearest-neighbor and 2-opt baselines, and visualizes routes for TSP-20 instances.

这个项目用于演示强化学习在 TSP 旅行商问题上的应用：使用简化版注意力策略网络进行路径构造，并与贪心最近邻、2-opt 局部搜索进行对比。

## Features

- Random Euclidean TSP instance generation.
- Gym-style TSP environment for policy-gradient training.
- Attention-based policy network implemented with PyTorch.
- REINFORCE training with greedy rollout baseline.
- Evaluation against nearest neighbor and NN-initialized 2-opt.
- Route comparison plotting for paper/report figures.

## Project Structure

```text
.
├── attention_policy.py   # Attention policy network
├── tsp_env.py            # TSP reinforcement learning environment
├── train_attention.py    # Training script
├── eval_attention.py     # Evaluation script
├── LOOK.py               # Route comparison visualization
├── utils.py              # TSP generation, nearest neighbor, 2-opt, metrics
├── requirements.txt      # Python dependencies
└── results/              # Generated models, CSV files, and figures (ignored by git)
```

## Quick Start

Create an environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

If PyTorch installation fails or you need CUDA support, install PyTorch from the official selector first, then install the remaining packages:

```bash
pip install numpy pandas matplotlib tqdm
```

Train the default TSP-20 policy:

```bash
python train_attention.py
```

Evaluate the trained model:

```bash
python eval_attention.py
```

Generate a four-panel route comparison figure:

```bash
python LOOK.py
```

Generated files are written to `results/`, including the model checkpoint, training curve, comparison CSV, and route plot. The `results/` directory is ignored by git because these artifacts can be regenerated.

## Evaluation Note

The reported gap columns compare each method against the NN-initialized `2-opt` result, not against a proven optimal TSP solution. Negative values can occur when another initialization plus 2-opt finds a shorter local optimum. For exact optimality gaps, compare against an exact solver or known benchmark optima.

## Reproducibility

The default training configuration is:

- `n_cities=20`
- `n_episodes=500`
- `batch_size=32`
- `seed=42`

Random instance generation accepts explicit seeds. Seeded generation is local to the helper function and does not reset NumPy's global random state.

## License

This project is released under the MIT License. See [LICENSE](LICENSE) for details.
