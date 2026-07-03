"""
基于注意力的策略网络（简化版 Attention Model）
天然处理无序城市集合，适合 TSP
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class AttentionPolicy(nn.Module):
    """使用注意力机制选择下一个城市"""

    def __init__(self, n_cities, embed_dim=64, hidden_dim=128):
        super().__init__()
        self.n_cities = n_cities
        self.embed_dim = embed_dim

        # 城市坐标嵌入
        self.city_embed = nn.Linear(2, embed_dim)

        # 查询（当前城市）和键（候选城市）的投影
        self.query_proj = nn.Linear(embed_dim, hidden_dim)
        self.key_proj = nn.Linear(embed_dim, hidden_dim)

        # 兼容性分数计算：把 [query, key] 映射为一个标量
        self.compat = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, coords, current_city, visited):
        """
        coords: (batch, n, 2) 或 (n, 2)
        current_city: (batch,) 或 标量——当前所在城市的索引
        visited: (batch, n) 或 (n,)——已访问掩码
        返回：未归一化分数 (logits)，形状 (batch, n) 或 (n,)
        """
        # 处理单样本
        single_input = (coords.dim() == 2)
        if single_input:
            coords = coords.unsqueeze(0)  # (1, n, 2)
            current_city = torch.tensor([current_city], dtype=torch.long, device=coords.device)
            visited = torch.tensor(visited, dtype=torch.float32, device=coords.device).unsqueeze(0)
        else:
            visited = visited.float()

        batch_size, n, _ = coords.shape
        device = coords.device

        # 1. 嵌入所有城市坐标
        city_embeds = self.city_embed(coords)  # (batch, n, embed_dim)

        # 2. 提取当前城市的嵌入
        current_embeds = city_embeds[torch.arange(batch_size), current_city]  # (batch, embed_dim)

        # 3. 计算查询和键
        Q = self.query_proj(current_embeds).unsqueeze(1)  # (batch, 1, hidden_dim)
        K = self.key_proj(city_embeds)  # (batch, n, hidden_dim)

        # 4. 拼接查询和每个键，计算兼容性分数
        Q_expand = Q.expand(-1, n, -1)  # (batch, n, hidden_dim)
        compat_input = torch.cat([Q_expand, K], dim=-1)  # (batch, n, 2*hidden_dim)
        scores = self.compat(compat_input).squeeze(-1)  # (batch, n)

        # 5. 屏蔽已访问城市
        scores = scores.masked_fill(visited.bool(), -1e9)

        if single_input:
            scores = scores.squeeze(0)
        return scores  # logits

    def get_action_probs(self, coords, current_city, visited):
        """返回动作概率分布（用于采样或评估）"""
        logits = self.forward(coords, current_city, visited)
        probs = F.softmax(logits, dim=-1)
        return probs