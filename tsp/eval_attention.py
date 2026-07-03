"""
评估注意力策略 vs 贪心 vs 2-opt
"""
import torch
import numpy as np
import pandas as pd
import time
import os
from attention_policy import AttentionPolicy
from utils import generate_random_tsp, compute_distance_matrix, nearest_neighbor, two_opt, gap_from_baseline


def greedy_rollout(policy, coords, device):
    n = len(coords)
    visited = np.zeros(n, dtype=np.float32)
    current = 0
    visited[0] = 1.0
    tour = [0]
    coords_t = torch.tensor(coords, dtype=torch.float32, device=device)
    with torch.no_grad():
        for _ in range(n-1):
            probs = policy.get_action_probs(coords_t, current, visited)
            action = torch.argmax(probs).item()
            tour.append(action)
            current = action
            visited[action] = 1.0
    if tour[-1] != tour[0]:
        tour.append(tour[0])
    # 计算长度
    length = sum(np.linalg.norm(coords[tour[i]] - coords[tour[i+1]]) for i in range(n))
    return tour, length


def evaluate_attention(model_path, n_cities=20, embed_dim=64, hidden_dim=128,
                       n_instances=10, seed_start=100):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    policy = AttentionPolicy(n_cities, embed_dim, hidden_dim).to(device)
    policy.load_state_dict(torch.load(model_path, map_location=device))
    policy.eval()

    results = []
    for i in range(n_instances):
        coords = generate_random_tsp(n_cities, seed=seed_start+i)
        dist = compute_distance_matrix(coords)
        row = {'Instance': i}

        # 贪心
        t0 = time.time()
        tour_nn, len_nn = nearest_neighbor(dist)
        t_nn = time.time()-t0
        row['Greedy'] = len_nn

        # 2-opt
        t0 = time.time()
        tour_2opt, len_2opt = two_opt(tour_nn.copy(), dist)
        t_2opt = time.time()-t0
        row['2opt'] = len_2opt

        # RL 贪婪解码
        t0 = time.time()
        tour_rl, len_rl = greedy_rollout(policy, coords, device)
        t_rl = time.time()-t0
        row['RL'] = len_rl

        # RL + 2opt
        _, len_rl2opt = two_opt(tour_rl.copy(), dist)
        row['RL+2opt'] = len_rl2opt

        # The comparison baseline is NN-initialized 2-opt, not a proven optimum.
        baseline = len_2opt
        row['Greedy_Gap_vs_2opt%'] = gap_from_baseline(len_nn, baseline)
        row['RL_Gap_vs_2opt%'] = gap_from_baseline(len_rl, baseline)
        row['RL+2opt_Gap_vs_2opt%'] = gap_from_baseline(len_rl2opt, baseline)

        results.append(row)

    df = pd.DataFrame(results)
    print("\n===== 注意力策略评估结果 =====")
    for col in ['Greedy', '2opt', 'RL', 'RL+2opt']:
        print(f"{col:12s}: {df[col].mean():.3f} ± {df[col].std():.3f}")
    for col in ['Greedy_Gap_vs_2opt%', 'RL_Gap_vs_2opt%', 'RL+2opt_Gap_vs_2opt%']:
        print(f"{col:12s}: {df[col].mean():.2f}% ± {df[col].std():.2f}%")
    return df


if __name__ == '__main__':
    model_path = 'results/attention_tsp20.pth'
    if not os.path.exists(model_path):
        print("模型不存在，请先运行 train_attention.py")
    else:
        df = evaluate_attention(model_path)
        df.to_csv('results/attention_comparison.csv', index=False)
        print("结果已保存至 results/attention_comparison.csv")
