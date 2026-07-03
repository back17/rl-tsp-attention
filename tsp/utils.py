"""
工具函数：生成随机TSP、贪心、2-opt
"""
import numpy as np


def generate_random_tsp(n_cities, seed=None):
    if seed is not None:
        rng = np.random.RandomState(seed)
        return rng.rand(n_cities, 2).astype(np.float32)
    return np.random.rand(n_cities, 2).astype(np.float32)


def compute_distance_matrix(coords):
    diff = coords[:, None, :] - coords[None, :, :]
    return np.sqrt((diff ** 2).sum(axis=-1))


def nearest_neighbor(dist_matrix, start=0):
    n = dist_matrix.shape[0]
    unvisited = set(range(n))
    unvisited.remove(start)
    tour = [start]
    current = start
    total_dist = 0.0
    while unvisited:
        next_city = min(unvisited, key=lambda j: dist_matrix[current, j])
        total_dist += dist_matrix[current, next_city]
        tour.append(next_city)
        unvisited.remove(next_city)
        current = next_city
    total_dist += dist_matrix[current, start]
    tour.append(start)
    return tour, total_dist


def two_opt(tour, dist_matrix, max_iterations=1000):
    n = len(tour) - 1  # exclude the duplicated start at the end
    improved = True
    it = 0
    best_dist = sum(dist_matrix[tour[i], tour[i+1]] for i in range(n))
    while improved and it < max_iterations:
        improved = False
        for i in range(1, n-1):
            for j in range(i+1, n):
                old_edges = (dist_matrix[tour[i-1], tour[i]] +
                             dist_matrix[tour[j], tour[(j+1) % n]])
                new_edges = (dist_matrix[tour[i-1], tour[j]] +
                             dist_matrix[tour[i], tour[(j+1) % n]])
                if new_edges < old_edges - 1e-10:
                    tour[i:j+1] = reversed(tour[i:j+1])
                    best_dist = best_dist - old_edges + new_edges
                    improved = True
                    it = 0
                    break
            if improved:
                break
        it += 1
    return tour, best_dist


def compute_tour_length(tour, dist_matrix):
    return sum(dist_matrix[tour[i], tour[i+1]] for i in range(len(tour)-1))


def gap_from_baseline(solution_len, baseline_len):
    if baseline_len > 0:
        return (solution_len - baseline_len) / baseline_len * 100.0
    return 0.0


def gap_from_optimal(solution_len, optimal_len):
    """Backward-compatible alias; prefer gap_from_baseline unless using true optima."""
    return gap_from_baseline(solution_len, optimal_len)
