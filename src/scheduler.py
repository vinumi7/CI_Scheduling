"""Decode one fixed job permutation and machine assignment."""
from dataclasses import dataclass
from src.data import Instance, MACHINES


@dataclass(frozen=True)
class ScheduledJob:
    job_id: str
    machine: str
    ready: float
    start: float
    end: float
    due: float
    weight: float


def earliest_start(ready, duration, intervals):
    """Return earliest time that permits uninterrupted processing."""
    start = ready
    for a, b in intervals:
        if start >= b:
            continue
        if start + duration <= a:
            break
        start = b
    return start


def decode(instance: Instance, order: list[str], assignment: dict[str, str]):
    by_id = {j.job_id: j for j in instance.jobs}
    if len(order) != len(by_id) or set(order) != set(by_id):
        raise ValueError("The permutation must contain every job exactly once")
    if set(assignment) != set(by_id):
        raise ValueError("Exactly one machine assignment is required per job")
    ready_by_machine = dict.fromkeys(MACHINES, 0.0)
    schedule = []
    for job_id in order:
        job = by_id[job_id]
        machine = assignment[job_id]
        if machine not in job.processing:
            raise ValueError(f"{job_id} is not eligible on {machine}")
        duration = job.processing[machine]
        ready = max(job.release, ready_by_machine[machine])
        start = earliest_start(ready, duration, instance.downtime[machine])
        end = start + duration
        schedule.append(ScheduledJob(job_id, machine, ready, start, end,
                                     job.due, job.weight))
        ready_by_machine[machine] = end
    return schedule
