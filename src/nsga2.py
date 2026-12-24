"""Explicit NSGA-II loop; exact evaluation is shared with future RF screening."""
from dataclasses import dataclass
from math import inf
from random import Random
from time import perf_counter

from src.chromosome import Chromosome, breed, random_chromosome
from src.fitness import evaluate_policy


@dataclass(frozen=True)
class Individual:
    chromosome: Chromosome
    objectives: tuple[float, float, float]
    generation: int
    evaluation: int


@dataclass
class ProposalStats:
    attempted: int = 0
    duplicates: int = 0
    random_fallback_attempts: int = 0


@dataclass
class RunResult:
    archive: list[Individual]
    pareto: list[Individual]
    population: list[Individual]
    history: list[dict]
    stats: ProposalStats
    seconds: float


def dominates(a, b):
    return all(x <= y for x, y in zip(a, b)) and any(x < y for x, y in zip(a, b))


def rank_and_crowd(scores):
    """Fast nondominated sorting, then objective-range-normalised crowding."""
    n = len(scores)
    dominated = [[] for _ in scores]
    counts = [0] * n
    for i in range(n):
        for j in range(i + 1, n):
            if dominates(scores[i], scores[j]):
                dominated[i].append(j)
                counts[j] += 1
            elif dominates(scores[j], scores[i]):
                dominated[j].append(i)
                counts[i] += 1
    fronts = []
    front = [i for i, count in enumerate(counts) if count == 0]
    ranks = [-1] * n
    crowd = [0.0] * n
    while front:
        next_front = []
        rank = len(fronts)
        fronts.append(front)
        for i in front:
            ranks[i] = rank
            for j in dominated[i]:
                counts[j] -= 1
                if counts[j] == 0:
                    next_front.append(j)
        if len(front) <= 2:
            for i in front:
                crowd[i] = inf
        else:
            for k in range(len(scores[0])):
                ordered = sorted(front, key=lambda i: scores[i][k])
                low, high = scores[ordered[0]][k], scores[ordered[-1]][k]
                if high == low:
                    continue
                crowd[ordered[0]] = crowd[ordered[-1]] = inf
                for pos in range(1, len(ordered) - 1):
                    i = ordered[pos]
                    crowd[i] += (scores[ordered[pos + 1]][k] -
                                 scores[ordered[pos - 1]][k]) / (high - low)
        front = next_front
    return fronts, ranks, crowd


def survive(pool, size):
    fronts, _, crowd = rank_and_crowd([p.objectives for p in pool])
    selected = []
    for front in fronts:
        space = size - len(selected)
        if space <= 0:
            break
        if len(front) <= space:
            selected.extend(pool[i] for i in front)
        else:
            selected.extend(pool[i] for i in sorted(front, key=lambda i: -crowd[i])[:space])
    return selected


def tournament(population, ranks, crowd, rng):
    i, j = rng.sample(range(len(population)), 2)
    key_i, key_j = (ranks[i], -crowd[i]), (ranks[j], -crowd[j])
    if key_i == key_j:
        return population[rng.choice((i, j))].chromosome
    return population[i if key_i < key_j else j].chromosome


def propose(instance, population, count, seen, rng, stats):
    """Unique machine-queue policies; random fallback if breeding stalls."""
    if population:
        _, ranks, crowd = rank_and_crowd([p.objectives for p in population])
    batch = []
    blocked = set(seen)
    limit = max(1000, count * 50)
    for attempt in range(limit * 2):
        if len(batch) == count:
            return batch
        if population and attempt < limit:
            a = tournament(population, ranks, crowd, rng)
            b = tournament(population, ranks, crowd, rng)
            candidate = breed(a, b, instance, rng)
        else:
            candidate = random_chromosome(instance, rng)
            if population:
                stats.random_fallback_attempts += 1
        stats.attempted += 1
        signature = candidate.signature(instance)
        if signature in blocked:
            stats.duplicates += 1
            continue
        batch.append(candidate)
        blocked.add(signature)
    if len(batch) != count:
        raise RuntimeError("Unable to generate enough unique machine-queue policies")
    return batch


def update_pareto(front, item):
    # Equal objective vectors may represent distinct feasible policies.
    if any(dominates(p.objectives, item.objectives) for p in front):
        return front
    return [p for p in front if not dominates(item.objectives, p.objectives)] + [item]


def run_nsga2(benchmark, population_size=100, budget=10000, seed=42):
    if not 2 <= population_size <= budget:
        raise ValueError("Require 2 <= population size <= evaluation budget")
    instance = benchmark.scenarios[0][1]
    rng = Random(seed)
    seen = set()
    stats = ProposalStats()
    archive, population, front, history = [], [], [], []
    started = perf_counter()
    generation = 0
    while len(archive) < budget:
        count = min(population_size, budget - len(archive))
        candidates = propose(instance, population, count, seen, rng, stats)
        evaluated = []
        for candidate in candidates:
            signature = candidate.signature(instance)
            if signature in seen:
                raise RuntimeError("Duplicate exact evaluation")
            result = evaluate_policy(benchmark, candidate.order, candidate.assignment(instance))
            item = Individual(candidate, result.mean_objectives, generation, len(archive) + 1)
            seen.add(signature)
            archive.append(item)
            evaluated.append(item)
            front = update_pareto(front, item)
        population = survive(population + evaluated, population_size)
        history.append({
            "generation": generation, "exact_evaluations": len(archive),
            "scenario_decodes": 7 * len(archive), "pareto_size": len(front),
            "best_makespan": min(p.objectives[0] for p in front),
            "best_weighted_tardiness": min(p.objectives[1] for p in front),
            "best_direct_waiting": min(p.objectives[2] for p in front),
            "attempted": stats.attempted, "duplicate_proposals": stats.duplicates,
            "random_fallback_attempts": stats.random_fallback_attempts,
        })
        generation += 1
    return RunResult(archive, front, population, history, stats, perf_counter() - started)
