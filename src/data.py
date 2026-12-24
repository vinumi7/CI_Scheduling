"""Read and validate an instance without external Python dependencies."""
import csv
from dataclasses import dataclass
from pathlib import Path
from math import isfinite

MACHINES = ("M1", "M2", "M3")


@dataclass(frozen=True)
class Job:
    job_id: str
    release: float
    due: float
    weight: float
    processing: dict[str, float]


@dataclass(frozen=True)
class Instance:
    jobs: tuple[Job, ...]
    downtime: dict[str, tuple[tuple[float, float], ...]]


def number(value: str, name: str) -> float:
    value = float(value)
    if not isfinite(value) or value < 0:
        raise ValueError(f"{name}: expected a finite, nonnegative number")
    return value


def merge_intervals(intervals):
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return tuple(merged)


def load_instance(folder: Path) -> Instance:
    jobs = []
    seen = set()
    with (folder / "jobs.csv").open(newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            job_id = row["job_id"].strip()
            if not job_id or job_id in seen:
                raise ValueError(f"Missing or duplicate job ID: {job_id}")
            seen.add(job_id)
            processing = {}
            for machine in MACHINES:
                value = row[f"p_{machine.lower()}"].strip()
                if value:
                    duration = number(value, "processing time")
                    if duration <= 0:
                        raise ValueError("Processing times must be positive")
                    processing[machine] = duration
            weight = number(row["weight"], "weight")
            if not processing or weight <= 0:
                raise ValueError(f"Invalid eligibility or weight for {job_id}")
            jobs.append(Job(job_id, number(row["release_time"], "release time"),
                            number(row["due_date"], "due date"), weight, processing))
    if len(jobs) != 10:
        raise ValueError("This project currently expects exactly ten jobs")
    downtime = {machine: [] for machine in MACHINES}
    with (folder / "downtime.csv").open(newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            machine = row["machine_id"].strip()
            if machine not in downtime:
                raise ValueError(f"Unknown machine: {machine}")
            start = number(row["start"], "downtime start")
            end = number(row["end"], "downtime end")
            if end <= start:
                raise ValueError("Downtime end must be greater than start")
            downtime[machine].append((start, end))
    return Instance(tuple(jobs), {m: merge_intervals(v) for m, v in downtime.items()})
