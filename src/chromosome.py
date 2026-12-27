"""Shared scheduling chromosome and genetic operators."""
from dataclasses import dataclass
from random import Random
from src.data import Instance, MACHINES


@dataclass(frozen=True)
class Chromosome:
    order: tuple[str, ...]
    machines: tuple[str, ...]  # aligned with instance.jobs, NOT with order

    def assignment(self, instance: Instance):
        return {j.job_id: m for j, m in zip(instance.jobs, self.machines)}

    def signature(self, instance: Instance):
        assignment = self.assignment(instance)
        return tuple(tuple(j for j in self.order if assignment[j] == m) for m in MACHINES)


def random_chromosome(instance: Instance, rng: Random):
    order = [j.job_id for j in instance.jobs]
    rng.shuffle(order)
    machines = tuple(rng.choice([m for m in MACHINES if m in j.processing])
                     for j in instance.jobs)
    return Chromosome(tuple(order), machines)


def order_crossover(a, b, rng: Random):
    if len(a) < 2:
        return tuple(a)
    lo, hi = sorted(rng.sample(range(len(a) + 1), 2))
    child = [None] * len(a)
    child[lo:hi] = a[lo:hi]
    used = set(a[lo:hi])
    # Standard cyclic OX: fill empty slots from the second parent's cyclic order.
    remaining = [j for j in b[hi:] + b[:hi] if j not in used]
    slots = list(range(hi, len(a))) + list(range(lo))
    for index, value in zip(slots, remaining):
        child[index] = value
    return tuple(child)


def breed(a: Chromosome, b: Chromosome, instance: Instance, rng: Random,
          crossover=0.90, swap=0.20, mutation_rate=None):
    """Mutation rate is the per-job machine reassignment probability."""
    if mutation_rate is None:
        mutation_rate = 1 / len(instance.jobs)
    if not all(0 <= p <= 1 for p in (crossover, swap, mutation_rate)):
        raise ValueError("Genetic probabilities must lie in [0, 1]")
    if rng.random() < crossover:
        order = list(order_crossover(a.order, b.order, rng))
        machines = [rng.choice((x, y)) for x, y in zip(a.machines, b.machines)]
    else:
        order, machines = list(a.order), list(a.machines)
    if len(order) >= 2 and rng.random() < swap:
        i, j = rng.sample(range(len(order)), 2)
        order[i], order[j] = order[j], order[i]
    for i, job in enumerate(instance.jobs):
        if rng.random() < mutation_rate:
            alternatives = [m for m in MACHINES if m in job.processing and m != machines[i]]
            if alternatives:
                machines[i] = rng.choice(alternatives)
    return Chromosome(tuple(order), tuple(machines))
