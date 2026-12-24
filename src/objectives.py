"""All three objective values are minimised."""
from src.scheduler import ScheduledJob


def evaluate(schedule: list[ScheduledJob]) -> tuple[float, float, float]:
    makespan = max(job.end for job in schedule)
    weighted_tardiness = sum(job.weight * max(0, job.end - job.due)
                             for job in schedule)
    downtime_waiting = sum(job.start - job.ready for job in schedule)
    return makespan, weighted_tardiness, downtime_waiting
