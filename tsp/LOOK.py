"""
绘制四种算法的路径对比图（用于论文图5.2）
"""
import torch
import numpy as np
import matplotlib.pyplot as plt
import os

from attention_policy import AttentionPolicy
from utils import (generate_random_tsp, compute_distance_matrix,
                   nearest_neighbor, two_opt)


# ---------- 1. 定义 greedy_rollout（与 eval_attention.py 中相同）----------
def greedy_rollout(policy, coords, device):
    n = len(coords)
    visited = np.zeros(n, dtype=np.float32)
    current = 0
    visited[0] = 1.0
    tour = [0]
    coords_t = torch.tensor(coords, dtype=torch.float32, device=device)
    with torch.no_grad():
        for _ in range(n - 1):
            probs = policy.get_action_probs(coords_t, current, visited)
            action = torch.argmax(probs).item()
            tour.append(action)
            current = action
            visited[action] = 1.0
    # 补上回到起点
    tour.append(tour[0])
    return tour


def main():
    # ---------- 2. 加载模型 ----------
    model_path = 'results/attention_tsp20.pth'   # 确保路径正确
    device = 'cpu'

    if not os.path.exists(model_path):
        print(f"模型文件不存在: {model_path}")
        print("请确认 'results/attention_tsp20.pth' 存在，或修改 model_path")
        raise SystemExit(1)

    policy = AttentionPolicy(n_cities=20, embed_dim=64, hidden_dim=128).to(device)
    policy.load_state_dict(torch.load(model_path, map_location=device))
    policy.eval()

    # ---------- 3. 生成一个测试实例 ----------
    n_cities = 20
    seed = 100
    coords = generate_random_tsp(n_cities, seed=seed)
    dist_matrix = compute_distance_matrix(coords)

    # ---------- 4. 获取四种路径 ----------
    tour_nn, _ = nearest_neighbor(dist_matrix, start=0)
    tour_2opt, _ = two_opt(tour_nn.copy(), dist_matrix)
    tour_rl = greedy_rollout(policy, coords, device)
    tour_rl2opt, _ = two_opt(tour_rl.copy(), dist_matrix)

    # ---------- 5. 绘图 ----------
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))

    titles = ['Greedy (NN)', '2-opt', 'RL (Ours)', 'RL + 2-opt']
    tours = [tour_nn, tour_2opt, tour_rl, tour_rl2opt]

    for ax, tour, title in zip(axes, tours, titles):
        pts = coords[tour]
        ax.plot(pts[:, 0], pts[:, 1], 'o-', markersize=6, linewidth=1.5)
        ax.scatter(coords[0, 0], coords[0, 1], c='red', s=80, zorder=5, label='Start')
        ax.set_title(title, fontsize=12)
        ax.set_aspect('equal')
        ax.axis('off')

    plt.tight_layout()
    save_path = 'results/route_comparison.png'
    os.makedirs('results', exist_ok=True)
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.show()
    print(f"路径对比图已保存至: {save_path}")


if __name__ == '__main__':
    main()
