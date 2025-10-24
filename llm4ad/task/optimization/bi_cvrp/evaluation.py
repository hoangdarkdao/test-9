from __future__ import annotations

from typing import Any, List
import numpy as np
from llm4ad.base import Evaluation
from llm4ad.task.optimization.bi_cvrp.get_instance import GetData
from llm4ad.task.optimization.bi_cvrp.template import template_program, task_description
import random

__all__ = ['BICVRPEvaluation']

def compute_route_length(route: np.ndarray, distance_matrix: np.ndarray) -> float:
    if len(route) <= 1:
        return 0.0
    return np.sum(distance_matrix[route[:-1], route[1:]])

def evaluate_solution(routes: list[np.ndarray], distance_matrix: np.ndarray):
    total_distance = 0.0
    longest_route = 0.0
    for route in routes:
        d = compute_route_length(route, distance_matrix)
        total_distance += d
        longest_route = max(longest_route, d)
    return total_distance, longest_route

def dominates(a, b):
    """True if a dominates b (minimization)."""
    return all(x <= y for x, y in zip(a, b)) and any(x < y for x, y in zip(a, b))

def random_solution(num_customers: int, capacity: float, demand: np.ndarray) -> list[np.ndarray]:
    customers = list(range(1, num_customers + 1))
    random.shuffle(customers)
    routes = []
    current_route = [0]
    current_load = 0.0
    for customer in customers:
        if current_load + demand[customer] <= capacity:
            current_route.append(customer)
            current_load += demand[customer]
        else:
            current_route.append(0)
            routes.append(np.array(current_route))
            current_route = [0, customer]
            current_load = demand[customer]
    current_route.append(0)
    routes.append(np.array(current_route))
    return routes

def is_feasible_solution(routes: List[np.ndarray], demand: np.ndarray, capacity: float) -> bool:
    """
    Check if all routes satisfy the vehicle capacity constraint, visit each customer exactly once,
    and have no duplicate visits. Routes are numpy arrays starting and ending with depot index 0.
    """
    all_customers = set(range(1, len(demand)))
    visited = []
    for route in routes:
        if route[0] != 0 or route[-1] != 0:
            return False
        if len(route) == 2:
            continue
        customers = route[1:-1]
        load = sum(demand[customers])
        if load > capacity:
            return False
        visited.extend(customers.tolist())
    visited_set = set(visited)
    if len(visited) != len(visited_set):
        return False
    if visited_set != all_customers:
        return False
    return True

def evaluate(instance_data, n_instance, capacity, evaluate_func: callable):
    """
    Evaluate the heuristic on multiple instances.
    Returns: (mean_total_distance, mean_longest_route) over all instances.
    Both are minimization objectives.
    """
    total_distance_scores = np.zeros(n_instance)
    longest_route_scores = np.zeros(n_instance)
    archives = []

    for i, (coords, demand, distance_matrix) in enumerate(instance_data):
        init_solutions = [random_solution(len(demand)-1, capacity, demand) for _ in range(10)]
        archive = [(s, evaluate_solution(s, distance_matrix)) for s in init_solutions]
        for _ in range(2000):
            s_prime = evaluate_func(archive, coords, demand, distance_matrix, capacity)
            if not is_feasible_solution(s_prime, demand, capacity):
                continue
            f_prime = evaluate_solution(s_prime, distance_matrix)
            if not any(dominates(f, f_prime) for _, f in archive):
                archive = [(s, f) for s, f in archive if not dominates(f_prime, f)]
                archive.append((s_prime, f_prime))
        
        # Compute average total_distance and longest_route over the archive
        if len(archive) > 0:
            objs = np.array([f for _, f in archive])
            total_distance_scores[i] = np.mean(objs[:, 0])
            longest_route_scores[i] = np.mean(objs[:, 1])
        else:
            total_distance_scores[i] = float('inf')
            longest_route_scores[i] = float('inf')
        
        archives.append(objs.tolist() if len(archive) > 0 else [])

    return np.mean(total_distance_scores), np.mean(longest_route_scores)

class BICVRPEvaluation(Evaluation):
    def __init__(self, **kwargs):
        super().__init__(
            template_program=template_program,
            task_description=task_description,
            use_numba_accelerate=False,
            timeout_seconds=90
        )
        self.n_instance = 8
        self.problem_size = 100
        getData = GetData(self.n_instance, self.problem_size)
        self._datasets, self.cap = getData.generate_instances()

    def evaluate_program(self, program_str: str, callable_func: callable):
        return evaluate(self._datasets, self.n_instance, self.cap, callable_func)

# ------------------- Evaluation Runner -------------------
import json
import multiprocessing
import warnings
warnings.filterwarnings("ignore")

def run_exec_and_eval(code_str, result_queue):
    try:
        local_vars = {}
        exec(code_str, globals(), local_vars)
        select_neighbor_func = local_vars["select_neighbor"]
        cvrp = BICVRPEvaluation()
        dist, longest = cvrp.evaluate_program('_', select_neighbor_func)
        result_queue.put([dist, longest])
    except Exception as e:
        result_queue.put(f"Error: {e}")

if __name__ == '__main__':
    import warnings
    warnings.filterwarnings("ignore")
    # Giả sử bạn có file JSON tương tự như BI-KP
    with open(f"Illustration/Bi CVRP/EoH/population_0/pop_1.json", "r") as f:
        data = json.load(f)

    for k in range(len(data)):
        if k == 0:  # Điều chỉnh index nếu cần
            for _ in range(1):
                select_neighbor_code = data[k]["function"]
                result_queue = multiprocessing.Queue()
                p = multiprocessing.Process(
                    target=run_exec_and_eval,
                    args=(select_neighbor_code, result_queue)
                )
                p.start()
                p.join(timeout=3600)

                if p.is_alive():
                    print(f"Timeout on code {k+1}, skipping.")
                    p.terminate()
                    p.join()
                    data[k]["score"] = data[k-1]["score"] if k > 0 else [float('inf'), float('inf')]
                    continue

                result = result_queue.get()
                if isinstance(result, str) and result.startswith("Error"):
                    print(f"Error on code {k+1}: {result}")
                    continue

                # Không normalize vì dùng giá trị thô
                data[k]["score"] = result
                print(f"Evaluating with code {k+1}... Score: {result}")