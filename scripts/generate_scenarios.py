"""Version 2: reproducible joint downtime and processing-time scenarios.

Thirty search scenarios (10 per severity) and ninety independent final-test
scenarios (30 per severity). Both use the same stratified disruption model.
Retained benchmark downtime is always respected. Machine-specific baseline
durations are multiplied by independent Uniform(0.85, 1.15) factors.
The original nominal instance remains in data/processed and is not a draw.
Only Python standard-library dependencies are used.
"""
import argparse
import hashlib
import json
import math
import random
from collections import Counter
from pathlib import Path
from statistics import median

BASE_SEED = 20261227
DRAW_COUNTS = {"search": 10, "stress": 30}  # Draws per severity.
PROCESSING_FACTOR_MIN = 0.85
PROCESSING_FACTOR_MAX = 1.15
SCHEMA_VERSION = 2
SEVERITIES = {"low": 0.25, "moderate": 0.50, "high": 1.0}
MACHINES = ("M1", "M2", "M3")


def merge(intervals):
    """Return the union of half-open intervals, merging touching intervals."""
    merged = []
    for start, end in sorted(intervals):
        if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end):
            raise ValueError(f"Invalid downtime interval: {start}, {end}")
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged


def nominal_calendar(instance):
    rows = instance["machines"]
    if len(rows) != 3 or {m["machine_id"] for m in rows} != set(MACHINES):
        raise ValueError("Expected exactly M1, M2 and M3")
    result = {}
    for m in rows:
        intervals = []
        for interval in m["unavailable_intervals"]:
            a, b = interval["start"], interval["end"]
            if not math.isclose(b - a, interval["duration"], rel_tol=0, abs_tol=1e-9):
                raise ValueError("Input downtime duration does not match its endpoints")
            intervals.append((a, b))
        result[m["machine_id"]] = merge(intervals)
    return {m: result[m] for m in MACHINES}


def processing_parameters(instance):
    jobs = instance["jobs"]
    if len(jobs) != instance["num_jobs"] or len({j["job_id"] for j in jobs}) != len(jobs):
        raise ValueError("Job count mismatch or duplicate job IDs")
    eligible_durations = []
    maxima = []
    releases = []
    for j in jobs:
        eligible = j["eligible_machines"]
        if not eligible or len(set(eligible)) != len(eligible) or not set(eligible) <= set(MACHINES):
            raise ValueError("Invalid eligibility")
        durations = [j["processing_times"][m] for m in eligible]
        if any(not math.isfinite(p) or p <= 0 for p in durations):
            raise ValueError("Processing durations must be finite and positive")
        release = j["release_time"]
        if not math.isfinite(release) or release < 0:
            raise ValueError("Invalid release time")
        eligible_durations.extend(durations)
        maxima.append(max(durations))
        releases.append(release)
    return median(eligible_durations), max(releases) + PROCESSING_FACTOR_MAX * sum(maxima)


def seed_for(instance_id, partition, severity, draw, stream):
    key = f"{BASE_SEED}|{instance_id}|{partition}|{severity}|{draw}|{stream}"
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big")


def add_interval(intervals, length, horizon, rng):
    start = rng.uniform(0, horizon)
    intervals.append([start, start + length])


def disrupt(nominal, severity, p, horizon, seed):
    rng = random.Random(seed)
    calendar = {m: [iv[:] for iv in nominal[m]] for m in MACHINES}
    length = SEVERITIES[severity] * p
    targets = [rng.choice(MACHINES)] if severity == "low" else MACHINES
    for m in targets:
        if calendar[m]:
            rng.choice(calendar[m])[1] += length
        else:
            add_interval(calendar[m], length, horizon, rng)
    if severity == "high":
        add_interval(calendar[rng.choice(MACHINES)], p, horizon, rng)
    return {m: merge(calendar[m]) for m in MACHINES}


def validate(calendar, nominal):
    if set(calendar) != set(MACHINES):
        raise ValueError("Missing or unexpected machine calendar")
    for m, intervals in calendar.items():
        if intervals != merge(intervals):
            raise ValueError("Downtime is not sorted and merged")
        # Extra disruption must never remove any nominal unavailability.
        for a, b in nominal[m]:
            if not any(x <= a and y >= b for x, y in intervals):
                raise ValueError("A scenario removed nominal downtime")


def processing_factors(instance, seed):
    rng = random.Random(seed)
    return {job["job_id"]: {
        m: rng.uniform(PROCESSING_FACTOR_MIN, PROCESSING_FACTOR_MAX)
        for m in MACHINES if m in job["eligible_machines"]
    } for job in sorted(instance["jobs"], key=lambda job: job["job_id"])}


def validate_factors(instance, factors):
    jobs = {j["job_id"]: j for j in instance["jobs"]}
    if set(factors) != set(jobs):
        raise ValueError("Scenario processing factors do not cover exactly the source jobs")
    for ident, job in jobs.items():
        if set(factors[ident]) != set(job["eligible_machines"]):
            raise ValueError("Scenario processing factors do not cover exactly the eligible machines")
        for m, f in factors[ident].items():
            if not math.isfinite(f) or not PROCESSING_FACTOR_MIN <= f <= PROCESSING_FACTOR_MAX:
                raise ValueError("Scenario processing factor outside permitted range")
            if not math.isfinite(job["processing_times"][m]*f) or job["processing_times"][m]*f <= 0:
                raise ValueError("Invalid scenario processing duration")


def validate_derived_source(instance):
    for job in instance["jobs"]:
        factors = job.get("processing_time_factors", {})
        if set(factors) != set(MACHINES) or len(set(factors.values())) != 3:
            raise ValueError("Phase 1 derived machine-specific processing times are required")
        for m, f in factors.items():
            if not 0.8 <= f <= 1.2 or not math.isclose(
                job["processing_times"][m], job["processing_time"]*f,
                rel_tol=1e-12, abs_tol=0
            ):
                raise ValueError("Invalid derived baseline processing time")


def make_record(name, level, draw, seed, processing_seed, calendar, factors):
    return {
        "scenario_id": name,
        "severity": level,
        "draw": draw,
        "seed": seed,
        "processing_seed": processing_seed,
        "processing_time_factors": factors,
        "machines": [
            {"machine_id": m, "unavailable_intervals": [
                {"start": a, "end": b, "duration": b - a}
                for a, b in calendar[m]
            ]}
            for m in MACHINES
        ],
    }


def signature(record):
    return json.dumps(record["machines"], sort_keys=True, separators=(",", ":"))


def joint_signature(record):
    return json.dumps(
        [record["machines"], record["processing_time_factors"]],
        sort_keys=True, separators=(",", ":")
    )


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def generate(input_dir, output_dir, size):
    paths = sorted(input_dir.glob(f"*_n{size}_*.json"))
    if len(paths) != 36:
        raise ValueError(f"Expected 36 source instances for {size} jobs; found {len(paths)}")
    counts = Counter()
    splits = Counter()
    all_seeds = set()
    coincident_stress = 0
    shared_joint_scenarios = 0
    total_factors = 0
    factor_min, factor_max = math.inf, -math.inf
    for path in paths:
        source_bytes = path.read_bytes()
        instance = json.loads(source_bytes)
        instance_id = instance["instance_id"]
        if instance_id != path.stem or instance["num_jobs"] != size:
            raise ValueError(f"Unexpected instance ID or job count: {path}")
        validate_derived_source(instance)
        nominal = nominal_calendar(instance)
        p, horizon = processing_parameters(instance)
        splits[instance["split"]] += 1
        records_by_partition = {}
        for partition, draws in DRAW_COUNTS.items():
            records = []
            for severity in SEVERITIES:
                for draw in range(1, draws + 1):
                    seed = seed_for(instance_id, partition, severity, draw, "downtime")
                    processing_seed = seed_for(instance_id, partition, severity, draw, "processing")
                    if seed == processing_seed or seed in all_seeds or processing_seed in all_seeds:
                        raise ValueError("Scenario seed collision")
                    all_seeds.update((seed, processing_seed))
                    calendar = disrupt(nominal, severity, p, horizon, seed)
                    validate(calendar, nominal)
                    factors = processing_factors(instance, processing_seed)
                    validate_factors(instance, factors)
                    flat = [f for job in factors.values() for f in job.values()]
                    total_factors += len(flat)
                    factor_min = min(factor_min, min(flat))
                    factor_max = max(factor_max, max(flat))
                    records.append(make_record(
                        f"{partition}_{severity}_{draw:02d}", severity, draw,
                        seed, processing_seed, calendar, factors
                    ))
            if len(records) != 3 * draws:
                raise ValueError("Wrong scenario count")
            records_by_partition[partition] = records
            counts[partition] += len(records)
            save_json(output_dir / partition / f"{instance_id}.json", {
                "schema_version": SCHEMA_VERSION,
                "instance_id": instance_id,
                "source_split": instance["split"],
                "num_jobs": size,
                "partition": partition,
                "source_sha256": hashlib.sha256(source_bytes).hexdigest(),
                "base_seed": BASE_SEED,
                "median_eligible_processing_duration": p,
                "insertion_horizon": horizon,
                "severity_multipliers": SEVERITIES,
                "draws_per_severity": draws,
                "processing_factor_range": [PROCESSING_FACTOR_MIN, PROCESSING_FACTOR_MAX],
                "processing_factor_model": "independent uniform per eligible job-machine pair",
                "scenario_count": len(records),
                "scenarios": records,
            })
        search_calendars = {signature(r) for r in records_by_partition["search"]}
        search_joint = {joint_signature(r) for r in records_by_partition["search"]}
        coincident_stress += sum(signature(r) in search_calendars
                                 for r in records_by_partition["stress"])
        shared_joint_scenarios += sum(joint_signature(r) in search_joint
                                      for r in records_by_partition["stress"])
    if shared_joint_scenarios:
        raise ValueError("A complete joint scenario was duplicated across partitions")
    summary = {
        "schema_version": SCHEMA_VERSION,
        "job_size": size,
        "instances": len(paths),
        "source_splits": dict(splits),
        "base_seed": BASE_SEED,
        "search_scenarios_per_instance": 3 * DRAW_COUNTS["search"],
        "unseen_scenarios_per_instance": 3 * DRAW_COUNTS["stress"],
        "search_scenarios": counts["search"],
        "unseen_scenarios": counts["stress"],
        "processing_factor_range": [PROCESSING_FACTOR_MIN, PROCESSING_FACTOR_MAX],
        "processing_factors_validated": total_factors,
        "observed_min_factor": factor_min,
        "observed_max_factor": factor_max,
        "distinct_random_stream_seeds": len(all_seeds),
        "unseen_draws_matching_a_search_calendar_by_chance": coincident_stress,
        "shared_complete_joint_scenarios": shared_joint_scenarios,
        "validation": "Passed: valid merged intervals, nominal coverage, factor bounds, unique seeds, independent partitions and scenario counts.",
        "note": "Synthetic uncertainty, not observed breakdowns. Final-test files are stored under stress; do not use them to fit, tune, select or optimise policies. Compare frozen policies only. Calendar coincidences can occur by chance. Nominal source is deliberately not included in either partition.",
    }
    save_json(output_dir / f"summary_{size}.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, choices=(10, 30, 50), default=10)
    parser.add_argument("--input", type=Path, default=Path("data/processed/instances"))
    parser.add_argument("--output", type=Path, default=Path("data/scenarios"))
    args = parser.parse_args()
    generate(args.input, args.output, args.jobs)
