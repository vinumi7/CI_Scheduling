"""Shared exact-budget engine for NSGA-II, screening controls and random search."""
from dataclasses import dataclass, field
from math import inf, isfinite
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
    completed_seconds: float = field(default=0.0, compare=False)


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
    stop_reason: str = "evaluation_budget"
    time_limit_seconds: float | None = None

    @property
    def comparison_archive(self):
        """For time experiments, exclude fitness completed after the common cutoff."""
        if self.time_limit_seconds is None:
            return self.archive
        return [p for p in self.archive if p.completed_seconds <= self.time_limit_seconds]

    @property
    def comparison_pareto(self):
        if self.time_limit_seconds is None:
            return self.pareto
        front = []
        for p in self.comparison_archive:
            front = update_pareto(front, p)
        return front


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


def propose(instance, population, count, seen, rng, stats, mutation_rate=None, swap_probability=0.20):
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
            candidate = breed(a, b, instance, rng, swap=swap_probability, mutation_rate=mutation_rate)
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


def run_nsga2(benchmark, population_size=100, budget=10000, seed=42,
              mutation_rate=None, swap_probability=0.20, time_limit=None):
    return run_search(benchmark, population_size, budget, seed,
                      mutation_rate, swap_probability, time_limit)[0]


def run_random_search(benchmark, population_size=100, budget=10000, seed=42,
                      time_limit=None):
    return run_search(benchmark, population_size, budget, seed,
                      time_limit=time_limit, random_only=True)[0]


def validate_run(benchmark, population_size, budget, time_limit, mutation_rate, swap_probability):
    if benchmark.partition != "search" or len(benchmark.scenarios) != 30:
        raise ValueError("Optimisation requires the 30 search scenarios only")
    if type(population_size) is not int or population_size < 2:
        raise ValueError("Population size must be at least two")
    if budget is not None and (type(budget) is not int or budget < population_size):
        raise ValueError("Evaluation budget must be >= population size")
    if time_limit is not None and (not isfinite(time_limit) or time_limit <= 0):
        raise ValueError("Time limit must be positive and finite")
    if budget is None and time_limit is None:
        raise ValueError("Specify an evaluation budget or a time limit")
    rate = 1 / len(benchmark.nominal.jobs) if mutation_rate is None else mutation_rate
    if not all(isfinite(v) and 0 <= v <= 1 for v in (rate, swap_probability)):
        raise ValueError("Mutation probabilities must lie in [0, 1]")
    return rate


def run_search(benchmark, population_size=100, budget=10000, seed=42,
               mutation_rate=None, swap_probability=0.20, time_limit=None,
               screening_factory=None, random_only=False, pool_multiplier=3,
               warmup_generations=6, minimum_training=300):
    """Common evaluator and survivor loop; a screen only chooses among proposals.

    With budget=None, a cooperative wall-clock deadline is used. The current
    atomic operation can finish past that deadline; actual runtime is recorded.
    No new exact evaluation is started after the deadline.
    """
    started = perf_counter()
    rate = validate_run(benchmark, population_size, budget, time_limit,
                        mutation_rate, swap_probability)
    if type(pool_multiplier) is not int or pool_multiplier < 2:
        raise ValueError("Screening pool multiplier must be an integer >= 2")
    if warmup_generations < 1 or minimum_training < 2:
        raise ValueError("Invalid warmup configuration")
    if random_only and screening_factory is not None:
        raise ValueError("Random search cannot use a screening model")
    deadline = None if time_limit is None else started + time_limit
    def expired():
        return deadline is not None and perf_counter() >= deadline

    instance = benchmark.nominal
    strategy = screening_factory(benchmark, seed) if screening_factory else None
    rng = Random(seed)
    seen = set()
    stats = ProposalStats()
    archive, population, front, history = [], [], [], []
    generation = 0
    while (budget is None or len(archive) < budget) and not expired():
        count = population_size if budget is None else min(population_size, budget-len(archive))
        screening = (strategy is not None and generation >= warmup_generations
                     and len(archive) >= minimum_training)
        mode = "random_search" if random_only else ("warmup" if strategy else "nsga2")
        parents = [] if random_only else population
        # Generate the same kind of larger pool for both screening methods.
        pool_count = count * pool_multiplier if screening else count
        candidates = propose(instance, parents, pool_count, seen, rng, stats, rate, swap_probability)
        if expired():
            break
        if screening:
            selections, mode = strategy.select(candidates, count, archive, generation)
        else:
            selections = [(i, mode) for i in range(count)]
        evaluated = []
        for index, kind in selections:
            if expired():
                break
            candidate = candidates[index]
            signature = candidate.signature(instance)
            if signature in seen:
                raise RuntimeError("Duplicate exact evaluation")
            result = evaluate_policy(benchmark, candidate.order, candidate.assignment(instance))
            item = Individual(candidate, result.objectives, generation, len(archive)+1, perf_counter()-started)
            seen.add(signature)
            archive.append(item)
            evaluated.append(item)
            front = update_pareto(front, item)
            if strategy is not None:
                strategy.observe(index, item, screening)
        extra = strategy.finish(screening) if strategy is not None else {}
        if not evaluated:
            break
        if not random_only:
            population = survive(population + evaluated, population_size)
        history.append({
            "generation": generation, "mode": mode, "exact_evaluations": len(archive),
            "scenario_decodes": len(benchmark.scenarios)*len(archive),
            "pareto_size": len(front),
            "best_makespan": min(p.objectives[0] for p in front),
            "best_weighted_tardiness": min(p.objectives[1] for p in front),
            "best_tail_weighted_tardiness": min(p.objectives[2] for p in front),
            "attempted": stats.attempted, "duplicate_proposals": stats.duplicates,
            "random_fallback_attempts": stats.random_fallback_attempts,
            "candidate_pool": len(candidates),
            "elapsed_seconds": perf_counter()-started,
            **extra,
        })
        generation += 1
    reason = "evaluation_budget" if budget is not None and len(archive) == budget else "time_limit"
    return RunResult(archive, front, population, history, stats, perf_counter()-started, reason, time_limit), strategy
