"""Load the derived benchmark and only the seven search calendars."""
from dataclasses import dataclass
from hashlib import sha256
from math import isclose
from pathlib import Path
import json

from src.data import Instance, Job, MACHINES, merge_intervals, number


@dataclass(frozen=True)
class Benchmark:
    instance_id: str
    split: str
    scenarios: tuple[tuple[str, Instance], ...]


def read_calendar(machines):
    if len(machines) != len(MACHINES) or {m["machine_id"] for m in machines} != set(MACHINES):
        raise ValueError("Expected exactly M1, M2 and M3")
    result = {}
    for machine in machines:
        intervals = []
        for row in machine["unavailable_intervals"]:
            start = number(row["start"], "downtime start")
            end = number(row["end"], "downtime end")
            duration = number(row["duration"], "downtime duration")
            if end <= start or not isclose(end - start, duration, rel_tol=0, abs_tol=1e-9):
                raise ValueError("Invalid downtime interval")
            intervals.append((start, end))
        result[machine["machine_id"]] = merge_intervals(intervals)
    return result


def load_benchmark(instance_id: str, data_dir: Path = Path("data")) -> Benchmark:
    if not instance_id or Path(instance_id).name != instance_id:
        raise ValueError("Provide a single instance ID, not a path")
    source = (data_dir / "processed" / "instances" / f"{instance_id}.json").read_bytes()
    raw = json.loads(source)
    # No stress-calendar loading in this module.
    search = json.loads((data_dir / "scenarios" / "search" / f"{instance_id}.json").read_text())
    if (raw["instance_id"] != instance_id or search["instance_id"] != instance_id
            or search["source_sha256"] != sha256(source).hexdigest()
            or search["source_split"] != raw["split"]
            or search["num_jobs"] != raw["num_jobs"]
            or search["partition"] != "search"):
        raise ValueError("Benchmark and search calendar provenance mismatch")
    if raw["num_machines"] != len(MACHINES) or raw["num_jobs"] not in (10, 30, 50):
        raise ValueError("Unexpected instance dimensions")
    if raw["split"] not in ("development", "validation", "evaluation"):
        raise ValueError("Unexpected source split")
    jobs = []
    seen = set()
    for row in raw["jobs"]:
        ident = row["job_id"]
        if not ident or ident in seen:
            raise ValueError("Missing or duplicate job ID")
        seen.add(ident)
        eligible = row["eligible_machines"]
        if (not eligible or len(set(eligible)) != len(eligible)
                or not set(eligible) <= set(MACHINES)):
            raise ValueError("Invalid machine eligibility")
        processing = {m: number(row["processing_times"][m], "processing time") for m in eligible}
        if any(v <= 0 for v in processing.values()):
            raise ValueError("Processing durations must be positive")
        jobs.append(Job(ident, number(row["release_time"], "release time"),
                        number(row["due_date"], "due date"), number(row["weight"], "weight"),
                        processing))
    if len(jobs) != raw["num_jobs"]:
        raise ValueError("Job count mismatch")
    expected = ["nominal"] + [f"search_{level}_{draw:02d}"
                              for level in ("low", "moderate", "high") for draw in (1, 2)]
    records = search["scenarios"]
    if search["scenario_count"] != 7 or [r["scenario_id"] for r in records] != expected:
        raise ValueError("Expected the seven named search calendars")
    seeds = [r["seed"] for r in records[1:]]
    if records[0]["seed"] is not None or None in seeds or len(set(seeds)) != 6:
        raise ValueError("Invalid scenario draw seeds")
    nominal = read_calendar(raw["machines"])
    scenarios = []
    for record in records:
        calendar = read_calendar(record["machines"])
        if record["scenario_id"] == "nominal" and calendar != nominal:
            raise ValueError("Nominal calendar mismatch")
        for m, intervals in nominal.items():
            for a, b in intervals:
                if not any(x <= a and y >= b for x, y in calendar[m]):
                    raise ValueError("Scenario removed nominal unavailability")
        scenarios.append((record["scenario_id"], Instance(tuple(jobs), calendar)))
    return Benchmark(instance_id, raw["split"], tuple(scenarios))
