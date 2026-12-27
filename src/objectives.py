"""Per-scenario metrics and cross-scenario minimisation objectives."""
from math import isfinite
from statistics import mean
from src.scheduler import ScheduledJob

OBJECTIVE_NAMES = ("makespan", "weighted_tardiness", "tail_weighted_tardiness")


def evaluate(schedule: list[ScheduledJob]) -> tuple[float, float]:
    """Makespan and weighted tardiness for ONE scenario; risk requires multiple."""
    makespan = max(job.end for job in schedule)
    weighted_tardiness = sum(job.weight * max(0, job.end - job.due)
                             for job in schedule)
    return makespan, weighted_tardiness


def aggregate_objectives(scores) -> tuple[float, float, float]:
    """Average makespan, average tardiness, mean of largest 10% tardinesses."""
    scores = list(scores)
    if not scores or len(scores) % 10 != 0:
        raise ValueError("Worst-10% aggregation expects a positive multiple of ten scenarios")
    if any(len(row) != 2 or any(not isfinite(v) or v < 0 for v in row)
           for row in scores):
        raise ValueError("Invalid per-scenario objective values")
    makespans, tardiness = zip(*scores)
    tail_count = len(scores) // 10
    return mean(makespans), mean(tardiness), mean(sorted(tardiness, reverse=True)[:tail_count])
