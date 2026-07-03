"""
TSP环境：基于Gym风格的强化学习环境
状态：当前城市坐标 + 已访问城市的二进制掩码
动作：选择下一个未访问的城市
奖励：-d(当前, 下一) 的累积（密集奖励）
"""
import numpy as np


class TSPEnv:
    """求解旅行商问题的RL环境"""

    def __init__(self, coords):
        self.coords = np.array(coords, dtype=np.float32)
        self.n_cities = len(coords)
        diff = self.coords[:, None, :] - self.coords[None, :, :]
        self.dist_matrix = np.sqrt((diff ** 2).sum(axis=-1))
        self.state_dim = 2 * self.n_cities
        self.action_dim = self.n_cities
        self.reset()

    def reset(self, start_city=0):
        self.current_city = start_city
        self.visited = np.zeros(self.n_cities, dtype=np.float32)
        self.visited[start_city] = 1.0
        self.tour = [start_city]
        self.total_distance = 0.0
        self.steps = 0
        return self._get_state()

    def _get_state(self):
        """新状态：到各城市的距离 + 访问掩码"""
        # 获取当前城市到所有城市的距离
        dists = self.dist_matrix[self.current_city]  # shape (n,)
        # 拼接距离和掩码
        state = np.concatenate([dists, self.visited]).astype(np.float32)
        return state

    def step(self, action):
        if self.visited[action] == 1.0:
            return self._get_state(), -100.0, False, {"illegal": True}
        step_distance = self.dist_matrix[self.current_city, action]
        self.current_city = action
        self.visited[action] = 1.0
        self.tour.append(action)
        self.total_distance += step_distance
        self.steps += 1
        done = (self.steps == self.n_cities - 1)
        reward = -step_distance
        if done:
            return_distance = self.dist_matrix[action, self.tour[0]]
            self.total_distance += return_distance
            reward -= return_distance
        return self._get_state(), reward, done, {}

    def get_valid_actions(self):
        return np.where(self.visited == 0)[0]

    def get_tour_length(self):
        return self.total_distance