"""
训练注意力策略网络：REINFORCE + Greedy Rollout Baseline
"""
import torch
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import os

from tsp_env import TSPEnv
from attention_policy import AttentionPolicy
from utils import generate_random_tsp, compute_distance_matrix, nearest_neighbor


def compute_tour_length(coords, tour):
    """计算给定路径的总距离（用于快速评估）"""
    tour = list(tour)
    if tour[-1] != tour[0]:
        tour = tour + [tour[0]]
    length = 0.0
    for i in range(len(tour) - 1):
        diff = coords[tour[i]] - coords[tour[i + 1]]
        length += np.sqrt(np.dot(diff, diff))
    return length


def greedy_rollout(policy, coords, device):
    """用策略的贪婪解码得到一条路径及其长度"""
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

    length = compute_tour_length(coords, tour)
    return tour, length


def train_attention(n_cities=20, n_episodes=500, batch_size=32,
                    embed_dim=64, hidden_dim=128, lr=1e-3, seed=42, save_dir='results'):
    os.makedirs(save_dir, exist_ok=True)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    print(f"Training Attention Policy for TSP-{n_cities}, episodes={n_episodes}")

    policy = AttentionPolicy(n_cities, embed_dim, hidden_dim).to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=lr)

    # 验证集
    val_instances = [generate_random_tsp(n_cities, seed=1000 + i) for i in range(10)]

    episode_lengths = []  # 训练时采样路径的平均长度
    baseline_lengths = []  # 贪婪基线的平均长度
    eval_results = []

    pbar = tqdm(range(1, n_episodes + 1))
    for episode in pbar:
        # 1. 生成一批实例
        batch_coords = [generate_random_tsp(n_cities, seed=seed * 10000 + episode * batch_size + i)
                        for i in range(batch_size)]

        # 2. 采样轨迹 & 收集 log_prob
        batch_log_probs = []
        batch_sample_lengths = []
        batch_baseline_lengths = []

        for coords in batch_coords:
            # --- 采样轨迹 ---
            env = TSPEnv(coords)
            state = env.reset(start_city=0)
            done = False
            log_probs_traj = []
            while not done:
                current = env.current_city
                visited = env.visited.copy()
                probs = policy.get_action_probs(
                    torch.tensor(coords, dtype=torch.float32, device=device),
                    current, visited
                )
                dist = torch.distributions.Categorical(probs)
                action = dist.sample()
                log_prob = dist.log_prob(action)
                log_probs_traj.append(log_prob)
                state, reward, done, info = env.step(action.item())

            sample_length = env.get_tour_length()
            batch_sample_lengths.append(sample_length)

            # --- 贪婪基线 ---
            _, baseline_length = greedy_rollout(policy, coords, device)
            batch_baseline_lengths.append(baseline_length)

            # 存储 log_prob（每个 step 的 log_prob 会在后面乘以优势）
            batch_log_probs.append(log_probs_traj)

        # 3. 计算优势：采样长度 - 贪婪基线长度（注意我们是最小化长度，所以优势为负时表示采样更好）
        # REINFORCE 最大化回报 = -长度。所以回报 R_sample = -sample_length, R_baseline = -baseline_length
        # 优势 = R_sample - R_baseline = -(sample_length - baseline_length)
        advantages = []
        for sl, bl in zip(batch_sample_lengths, batch_baseline_lengths):
            adv = -(sl - bl)  # 采样更短 → adv > 0；采样更长 → adv < 0
            advantages.append(adv)

        # 4. 归一化优势（稳定训练）
        adv_mean = np.mean(advantages)
        adv_std = np.std(advantages) + 1e-8
        advantages = [(a - adv_mean) / adv_std for a in advantages]

        # 5. 构建损失
        loss_terms = []
        for log_probs_traj, adv in zip(batch_log_probs, advantages):
            for lp in log_probs_traj:
                loss_terms.append(lp * adv)

        loss = -torch.stack(loss_terms).mean()

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        optimizer.step()

        # 6. 记录统计
        avg_sample = np.mean(batch_sample_lengths)
        avg_baseline = np.mean(batch_baseline_lengths)
        episode_lengths.append(avg_sample)
        baseline_lengths.append(avg_baseline)

        pbar.set_description(
            f"Ep {episode} | Sample: {avg_sample:.3f} | Baseline: {avg_baseline:.3f}"
        )

        # 7. 定期评估
        if episode % 50 == 0:
            all_lens = []
            for vcoords in val_instances:
                _, length = greedy_rollout(policy, vcoords, device)
                all_lens.append(length)
            eval_avg = np.mean(all_lens)
            eval_best = np.min(all_lens)
            eval_results.append((episode, eval_avg, eval_best))
            pbar.write(f"  [Eval] Avg: {eval_avg:.3f}, Best: {eval_best:.3f}")

    # 8. 保存模型
    torch.save(policy.state_dict(), os.path.join(save_dir, f'attention_tsp{n_cities}.pth'))

    # 9. 画训练曲线
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(episode_lengths, alpha=0.3, color='blue', label='Sampled')
    plt.plot(baseline_lengths, alpha=0.3, color='orange', label='Greedy Baseline')
    window = max(1, n_episodes // 30)
    smoothed_sample = np.convolve(episode_lengths, np.ones(window) / window, mode='valid')
    smoothed_base = np.convolve(baseline_lengths, np.ones(window) / window, mode='valid')
    plt.plot(np.arange(len(smoothed_sample)) + window // 2, smoothed_sample, 'b', label='Sample smoothed')
    plt.plot(np.arange(len(smoothed_base)) + window // 2, smoothed_base, 'orange', label='Base smoothed')
    plt.xlabel('Episode');
    plt.ylabel('Tour Length')
    plt.title(f'Attention Policy Training (TSP-{n_cities})')
    plt.legend();
    plt.grid(True)

    plt.subplot(1, 2, 2)
    if eval_results:
        eps, avgs, bests = zip(*eval_results)
        plt.plot(eps, avgs, 'o-', color='green', label='Eval Avg')
        plt.plot(eps, bests, 's-', color='blue', label='Eval Best')
        plt.legend()
        plt.xlabel('Episode');
        plt.ylabel('Tour Length')
        plt.title('Validation (Greedy Decoding)')
        plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f'attention_curve_{n_cities}.png'), dpi=150)
    plt.show()

    # 10. 与贪心对比
    print("\n最终验证集对比：")
    nn_lengths = []
    for vcoords in val_instances:
        dist = compute_distance_matrix(vcoords)
        _, length = nearest_neighbor(dist)
        nn_lengths.append(length)
    print(f"  贪心平均: {np.mean(nn_lengths):.3f}")
    if eval_results:
        print(f"  RL 平均 (贪婪解码): {eval_results[-1][1]:.3f}")

    return episode_lengths, eval_results


if __name__ == '__main__':
    train_attention(n_cities=20, n_episodes=500, batch_size=32)
