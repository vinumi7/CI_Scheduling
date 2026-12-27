"""Validate decoded schedules and evaluate one policy across search scenarios."""
from dataclasses import dataclass
from math import isclose, isfinite

from src.data import Instance, MACHINES
from src.scheduler import ScheduledJob, decode
from src.objectives import evaluate, aggregate_objectives
from src.benchmark import Benchmark

EPS = 1e-8


@dataclass(frozen=True)
class ScenarioResult:
    scenario_id: str
    schedule: tuple[ScheduledJob, ...]
    objectives: tuple[float, float]


@dataclass(frozen=True)
class FitnessResult:
    objectives: tuple[float, float, float]
    scenarios: tuple[ScenarioResult, ...]
    tail_scenario_ids: tuple[str, ...]


def validate_schedule(instance: Instance, schedule, order, assignment):
    """Independent feasibility checks; raises ValueError on any failure."""
    jobs = {j.job_id: j for j in instance.jobs}
    if (len(schedule) != len(jobs) or [s.job_id for s in schedule] != list(order)
            or len(order) != len(jobs) or set(order) != set(jobs)
            or set(assignment) != set(jobs)):
        raise ValueError("Job coverage, order or assignment mismatch")
    machine_end = dict.fromkeys(MACHINES, 0.0)
    for s in schedule:
        j = jobs[s.job_id]
        if s.machine != assignment[s.job_id] or s.machine not in j.processing:
            raise ValueError(f"Invalid assignment for {s.job_id}")
        if not all(isfinite(v) for v in (s.start, s.end, s.ready, s.due, s.weight)):
            raise ValueError("Nonfinite schedule value")
        expected_ready = max(j.release, machine_end[s.machine])
        if (s.start < expected_ready - EPS
                or not isclose(s.ready, expected_ready, rel_tol=0, abs_tol=EPS)
                or not isclose(s.end - s.start, j.processing[s.machine], rel_tol=0, abs_tol=EPS)
                or s.due != j.due or s.weight != j.weight):
            raise ValueError(f"Release, queue, duration or job attribute violation: {s.job_id}")
        for a, b in instance.downtime[s.machine]:
            if s.start < b - EPS and s.end > a + EPS:
                raise ValueError(f"Downtime overlap: {s.job_id}")
        machine_end[s.machine] = s.end


def evaluate_policy(benchmark: Benchmark, order, assignment) -> FitnessResult:
    """One exact search fitness call = 30 scenario decodes."""
    if benchmark.partition != "search" or len(benchmark.scenarios) != 30:
        raise ValueError("Search fitness requires exactly 30 search scenarios")
    return _evaluate(benchmark, order, assignment)


def evaluate_frozen_policy(benchmark: Benchmark, order, assignment) -> FitnessResult:
    """Evaluate a frozen policy on 90 unseen scenarios; never used in optimisation."""
    if benchmark.partition != "stress" or benchmark.split != "evaluation" or len(benchmark.scenarios) != 90:
        raise ValueError("Final fitness requires 90 unseen evaluation scenarios")
    return _evaluate(benchmark, order, assignment)


def _evaluate(benchmark, order, assignment):
    results = []
    for scenario_id, instance in benchmark.scenarios:
        schedule = decode(instance, order, assignment)
        validate_schedule(instance, schedule, order, assignment)
        scores = evaluate(schedule)
        if any(not isfinite(v) or v < -EPS for v in scores):
            raise ValueError("Invalid objective vector")
        results.append(ScenarioResult(scenario_id, tuple(schedule), scores))
    tail = sorted(results, key=lambda r: (-r.objectives[1], r.scenario_id))[:len(results)//10]
    return FitnessResult(aggregate_objectives(r.objectives for r in results), tuple(results),
                         tuple(r.scenario_id for r in tail))


def demo_policy(instance: Instance):
    """Deterministic smoke-test policy, NOT an optimisation or dispatch baseline."""
    order = [j.job_id for j in instance.jobs]
    assignment = {}
    for i, job in enumerate(instance.jobs):
        candidates = [m for m in MACHINES if m in job.processing]
        assignment[job.job_id] = candidates[i % len(candidates)]
    return order, assignment
