"""Algoritma pencarian jalur (BFS dan A*) ditulis dari nol."""

from __future__ import annotations

import heapq
import time
from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from environment import Coord, WarehouseEnv


@dataclass
class SearchResult:
    algorithm: str
    start: Coord
    goal: Coord
    path: List[Coord]
    steps: int
    cost: int
    expanded: int
    time_ms: float


def manhattan_heuristic(a: Coord, b: Coord, min_step_cost: int = 1) -> int:
    """Heuristik admissible untuk grid 4-arah: jarak Manhattan * biaya langkah terkecil."""
    return (abs(a[0] - b[0]) + abs(a[1] - b[1])) * min_step_cost


def _reconstruct_path(came_from: Dict[Coord, Optional[Coord]], goal: Coord) -> List[Coord]:
    path: List[Coord] = []
    current: Optional[Coord] = goal
    while current is not None:
        path.append(current)
        current = came_from[current]
    path.reverse()
    return path


def _path_cost(env: WarehouseEnv, path: List[Coord]) -> int:
    # Biaya dihitung dari setiap sel yang dimasuki setelah titik awal.
    return sum(env.step_cost(pos) for pos in path[1:])


def bfs(env: WarehouseEnv, start: Coord, goal: Coord) -> SearchResult:
    """Breadth-First Search (meminimalkan jumlah langkah, mengabaikan bobot biaya)."""
    t0 = time.perf_counter()

    queue: deque[Coord] = deque([start])
    came_from: Dict[Coord, Optional[Coord]] = {start: None}
    expanded = 0

    while queue:
        current = queue.popleft()
        expanded += 1
        if current == goal:
            path = _reconstruct_path(came_from, goal)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return SearchResult(
                algorithm="BFS",
                start=start,
                goal=goal,
                path=path,
                steps=len(path) - 1,
                cost=_path_cost(env, path),
                expanded=expanded,
                time_ms=elapsed_ms,
            )

        for nxt in env.neighbors(current):
            if nxt not in came_from:
                came_from[nxt] = current
                queue.append(nxt)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return SearchResult("BFS", start, goal, [], 0, -1, expanded, elapsed_ms)


def astar(env: WarehouseEnv, start: Coord, goal: Coord) -> SearchResult:
    """A* Search dengan heuristik Manhattan * min_step_cost (admissible & consistent)."""
    t0 = time.perf_counter()

    min_c = env.min_step_cost
    # Elemen heap: (f_score, tie_breaker, node)
    counter = 0
    open_heap: List[Tuple[int, int, Coord]] = [
        (manhattan_heuristic(start, goal, min_c), counter, start)
    ]
    came_from: Dict[Coord, Optional[Coord]] = {start: None}
    g_score: Dict[Coord, int] = {start: 0}
    closed = set()
    expanded = 0

    while open_heap:
        _, _, current = heapq.heappop(open_heap)
        if current in closed:
            continue
        closed.add(current)
        expanded += 1

        if current == goal:
            path = _reconstruct_path(came_from, goal)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return SearchResult(
                algorithm="A*",
                start=start,
                goal=goal,
                path=path,
                steps=len(path) - 1,
                cost=g_score[current],
                expanded=expanded,
                time_ms=elapsed_ms,
            )

        for nxt in env.neighbors(current):
            if nxt in closed:
                continue
            tentative_g = g_score[current] + env.step_cost(nxt)
            if tentative_g < g_score.get(nxt, 10**9):
                came_from[nxt] = current
                g_score[nxt] = tentative_g
                f_val = tentative_g + manhattan_heuristic(nxt, goal, min_c)
                counter += 1
                heapq.heappush(open_heap, (f_val, counter, nxt))

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return SearchResult("A*", start, goal, [], 0, -1, expanded, elapsed_ms)


def run_search(env: WarehouseEnv, start: Coord, goal: Coord, algo: str) -> SearchResult:
    key = algo.strip().lower()
    if key in ("astar", "a*", "a-star"):
        return astar(env, start, goal)
    if key == "bfs":
        return bfs(env, start, goal)
    raise ValueError(f"Algoritma tidak dikenal: {algo}. Pilih 'astar' atau 'bfs'.")


def build_distance_matrix(
    env: WarehouseEnv, nodes: List[Coord], algo: str
) -> Tuple[List[List[int]], Dict[Tuple[int, int], SearchResult]]:
    """Menghitung matriks biaya dan menyimpan hasil pencarian antar semua pasangan simpul."""
    n = len(nodes)
    matrix = [[0] * n for _ in range(n)]
    results: Dict[Tuple[int, int], SearchResult] = {}

    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            res = run_search(env, nodes[i], nodes[j], algo)
            if res.cost < 0:
                raise RuntimeError(f"Tidak ada jalur dari {nodes[i]} ke {nodes[j]}.")
            matrix[i][j] = res.cost
            results[(i, j)] = res

    return matrix, results
