"""Genetic Algorithm (ditulis dari nol) dan Brute Force untuk urutan kunjungan 8 rak."""

from __future__ import annotations

import itertools
import random
import time
from dataclasses import dataclass
from typing import List, Sequence, Tuple


@dataclass
class GAResult:
    best_order: List[int]        # indeks item (0..n-1)
    best_objective: float        # biaya gabungan (jarak + penalti prioritas fuzzy)
    path_cost: int               # biaya tempuh murni (berangkat -> semua item -> dock)
    priority_penalty: float      # kontribusi penalti prioritas fuzzy
    history_best: List[float]    # nilai terbaik tiap generasi
    elapsed_ms: float


def evaluate_order(
    order: Sequence[int],
    dist_matrix: List[List[int]],
    priorities: Sequence[float],
    alpha: float,
) -> Tuple[float, int, float]:
    """
    Menghitung nilai objektif (makin kecil makin baik) untuk suatu urutan kunjungan.

    Indeks dist_matrix: 0 = DOCK, 1..n = item 0..n-1.
    Rumus:
        objective = total_path_cost + alpha * sum((priority_i / 100) * arrival_cost_i)
    Sehingga item berprioritas fuzzy tinggi akan mendapat penalti besar jika dikunjungi belakangan.
    """
    current_node = 0
    cumulative_cost = 0
    penalty = 0.0

    for item_idx in order:
        target_node = item_idx + 1
        cumulative_cost += dist_matrix[current_node][target_node]
        penalty += (priorities[item_idx] / 100.0) * cumulative_cost
        current_node = target_node

    # Kembali ke DOCK
    cumulative_cost += dist_matrix[current_node][0]
    weighted_penalty = alpha * penalty
    return cumulative_cost + weighted_penalty, cumulative_cost, weighted_penalty


def order_crossover_ox1(
    parent1: Sequence[int], parent2: Sequence[int], rng: random.Random
) -> Tuple[List[int], List[int]]:
    """Order Crossover (OX1) yang selalu menghasilkan permutasi valid."""
    size = len(parent1)
    a, b = sorted(rng.sample(range(size), 2))

    def _make_child(p1: Sequence[int], p2: Sequence[int]) -> List[int]:
        child: List[int] = [-1] * size
        child[a : b + 1] = p1[a : b + 1]
        used = set(child[a : b + 1])
        pos = (b + 1) % size
        for gene in p2:
            if gene not in used:
                child[pos] = gene
                pos = (pos + 1) % size
        return child

    return _make_child(parent1, parent2), _make_child(parent2, parent1)


def swap_mutation(chromosome: List[int], mutation_rate: float, rng: random.Random) -> List[int]:
    """Mutasi tukar posisi dua gen secara acak."""
    mutated = chromosome[:]
    if rng.random() < mutation_rate:
        i, j = rng.sample(range(len(mutated)), 2)
        mutated[i], mutated[j] = mutated[j], mutated[i]
    return mutated


def tournament_selection(
    population: List[List[int]],
    scores: List[float],
    k: int,
    rng: random.Random,
) -> List[int]:
    """Seleksi turnamen untuk masalah minimisasi."""
    candidates = rng.sample(range(len(population)), min(k, len(population)))
    winner = min(candidates, key=lambda idx: scores[idx])
    return population[winner][:]


def run_ga(
    dist_matrix: List[List[int]],
    priorities: Sequence[float],
    alpha: float = 0.08,
    population_size: int = 80,
    generations: int = 120,
    crossover_rate: float = 0.85,
    mutation_rate: float = 0.2,
    tournament_k: int = 3,
    elitism_count: int = 2,
    seed: int = 42,
) -> GAResult:
    """Menjalankan Genetic Algorithm untuk mencari urutan kunjungan optimal."""
    t0 = time.perf_counter()
    rng = random.Random(seed)
    n_items = len(priorities)
    base = list(range(n_items))

    population: List[List[int]] = []
    for _ in range(population_size):
        chrom = base[:]
        rng.shuffle(chrom)
        population.append(chrom)

    history_best: List[float] = []
    global_best_order = population[0][:]
    global_best_obj = float("inf")
    global_best_path_cost = 0
    global_best_penalty = 0.0

    for _ in range(generations):
        evals = [evaluate_order(ind, dist_matrix, priorities, alpha) for ind in population]
        scores = [e[0] for e in evals]

        ranked = sorted(range(len(population)), key=lambda idx: scores[idx])
        best_idx = ranked[0]
        if scores[best_idx] < global_best_obj:
            global_best_obj, global_best_path_cost, global_best_penalty = evals[best_idx]
            global_best_order = population[best_idx][:]

        history_best.append(global_best_obj)

        # Elitism: pertahankan individu terbaik
        new_population: List[List[int]] = [population[idx][:] for idx in ranked[:elitism_count]]

        while len(new_population) < population_size:
            p1 = tournament_selection(population, scores, tournament_k, rng)
            p2 = tournament_selection(population, scores, tournament_k, rng)
            if rng.random() < crossover_rate:
                c1, c2 = order_crossover_ox1(p1, p2, rng)
            else:
                c1, c2 = p1, p2

            new_population.append(swap_mutation(c1, mutation_rate, rng))
            if len(new_population) < population_size:
                new_population.append(swap_mutation(c2, mutation_rate, rng))

        population = new_population

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return GAResult(
        best_order=global_best_order,
        best_objective=global_best_obj,
        path_cost=global_best_path_cost,
        priority_penalty=global_best_penalty,
        history_best=history_best,
        elapsed_ms=elapsed_ms,
    )


def run_brute_force(
    dist_matrix: List[List[int]],
    priorities: Sequence[float],
    alpha: float = 0.08,
) -> GAResult:
    """Pencarian eksak seluruh permutasi (n! kombinasi) sebagai pembanding GA."""
    t0 = time.perf_counter()
    n_items = len(priorities)
    best_order: List[int] = []
    best_obj = float("inf")
    best_path_cost = 0
    best_penalty = 0.0

    for perm in itertools.permutations(range(n_items)):
        obj, p_cost, pen = evaluate_order(perm, dist_matrix, priorities, alpha)
        if obj < best_obj:
            best_obj = obj
            best_path_cost = p_cost
            best_penalty = pen
            best_order = list(perm)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return GAResult(
        best_order=best_order,
        best_objective=best_obj,
        path_cost=best_path_cost,
        priority_penalty=best_penalty,
        history_best=[best_obj],
        elapsed_ms=elapsed_ms,
    )
