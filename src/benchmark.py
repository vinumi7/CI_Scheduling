"""Load Version 2 joint scenarios with explicit nominal and partition separation."""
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
    nominal: Instance
    partition: str = "search"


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
    """Optimisation loader: reads only the 30 search scenarios."""
    return _load_partition(instance_id, data_dir, "search")


def load_unseen_benchmark(instance_id: str, data_dir: Path = Path("data")) -> Benchmark:
    """Final evaluation only: call after settings and policies are frozen."""
    return _load_partition(instance_id, data_dir, "stress")


def _load_partition(instance_id: str, data_dir: Path, partition: str) -> Benchmark:
    if not instance_id or Path(instance_id).name != instance_id:
        raise ValueError("Provide a single instance ID, not a path")
    source = (data_dir / "processed" / "instances" / f"{instance_id}.json").read_bytes()
    raw = json.loads(source)
    if partition not in ("search", "stress"):
        raise ValueError("Invalid scenario partition")
    if partition == "stress" and raw["split"] != "evaluation":
        raise ValueError("Final unseen evaluation is restricted to evaluation instances")
    search = json.loads((data_dir / "scenarios" / partition / f"{instance_id}.json").read_text())
    if (raw["instance_id"] != instance_id or search["instance_id"] != instance_id
            or search["source_sha256"] != sha256(source).hexdigest()
            or search["source_split"] != raw["split"]
            or search["num_jobs"] != raw["num_jobs"]
            or search["partition"] != partition or search.get("schema_version") != 2):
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
    draws = 10 if partition == "search" else 30
    expected = [f"{partition}_{level}_{draw:02d}"
                for level in ("low", "moderate", "high") for draw in range(1, draws + 1)]
    records = search["scenarios"]
    if (search["scenario_count"] != 3 * draws
            or search.get("draws_per_severity") != draws
            or search.get("processing_factor_range") != [0.85, 1.15]
            or [r["scenario_id"] for r in records] != expected):
        raise ValueError("Unexpected Version 2 scenario count, names or factor range")
    seeds = [r[key] for r in records for key in ("seed", "processing_seed")]
    if any(type(x) is not int or x < 0 for x in seeds) or len(set(seeds)) != 6 * draws:
        raise ValueError("Invalid or duplicate random stream seeds")
    nominal = Instance(tuple(jobs), read_calendar(raw["machines"]))
    scenarios = []
    for record in records:
        level, draw = record["scenario_id"].split("_")[1:]
        if record["severity"] != level or record["draw"] != int(draw):
            raise ValueError("Scenario ID and severity/draw metadata mismatch")
        calendar = read_calendar(record["machines"])
        for m, intervals in nominal.downtime.items():
            for a, b in intervals:
                if not any(x <= a and y >= b for x, y in calendar[m]):
                    raise ValueError("Scenario removed nominal unavailability")
        factors = record["processing_time_factors"]
        if set(factors) != seen:
            raise ValueError("Scenario factors do not match source job IDs")
        varied_jobs = []
        for job in jobs:
            f = factors[job.job_id]
            if set(f) != set(job.processing):
                raise ValueError("Scenario factor eligibility mismatch")
            varied = {}
            for m, p in job.processing.items():
                factor = number(f[m], "scenario processing factor")
                if not 0.85 <= factor <= 1.15:
                    raise ValueError("Scenario processing factor outside ±15%")
                duration = number(p * factor, "scenario processing duration")
                if duration <= 0:
                    raise ValueError("Scenario duration must be positive")
                varied[m] = duration
            varied_jobs.append(Job(job.job_id, job.release, job.due, job.weight, varied))
        scenarios.append((record["scenario_id"], Instance(tuple(varied_jobs), calendar)))
    return Benchmark(instance_id, raw["split"], tuple(scenarios), nominal, partition)
