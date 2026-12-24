"""Reproducible machine-disruption calendars for the CI scheduling project.

Section 3.2: nominal + 2 draws per severity for optimisation,
nominal + 10 fresh draws per severity for separate stress evaluation.
Only the nominal calendar is intentionally shared. No job fields are modified.
Python standard library only.
"""
import argparse
import hashlib
import json
import math
import random
from collections import Counter
from pathlib import Path
from statistics import median

BASE_SEED = 20261224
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
    return median(eligible_durations), max(releases) + sum(maxima)


def seed_for(instance_id, partition, severity, draw):
    key = f"{BASE_SEED}|{instance_id}|{partition}|{severity}|{draw}"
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


def make_record(name, level, draw, seed, calendar):
    return {
        "scenario_id": name,
        "severity": level,
        "draw": draw,
        "seed": seed,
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
    for path in paths:
        source_bytes = path.read_bytes()
        instance = json.loads(source_bytes)
        instance_id = instance["instance_id"]
        if instance_id != path.stem or instance["num_jobs"] != size:
            raise ValueError(f"Unexpected instance ID or job count: {path}")
        nominal = nominal_calendar(instance)
        p, horizon = processing_parameters(instance)
        splits[instance["split"]] += 1
        records_by_partition = {}
        for partition, draws in (("search", 2), ("stress", 10)):
            records = [make_record("nominal", "nominal", 0, None, nominal)]
            for severity in SEVERITIES:
                for draw in range(1, draws + 1):
                    seed = seed_for(instance_id, partition, severity, draw)
                    if seed in all_seeds:
                        raise ValueError("Scenario seed collision")
                    all_seeds.add(seed)
                    calendar = disrupt(nominal, severity, p, horizon, seed)
                    validate(calendar, nominal)
                    records.append(make_record(
                        f"{partition}_{severity}_{draw:02d}", severity, draw, seed, calendar
                    ))
            if len(records) != 1 + 3 * draws:
                raise ValueError("Wrong scenario count")
            records_by_partition[partition] = records
            counts[partition] += len(records)
            counts[f"{partition}_modified"] += len(records) - 1
            save_json(output_dir / partition / f"{instance_id}.json", {
                "instance_id": instance_id,
                "source_split": instance["split"],
                "num_jobs": size,
                "partition": partition,
                "source_sha256": hashlib.sha256(source_bytes).hexdigest(),
                "base_seed": BASE_SEED,
                "median_eligible_processing_duration": p,
                "insertion_horizon": horizon,
                "severity_multipliers": SEVERITIES,
                "scenario_count": len(records),
                "scenarios": records,
            })
        search_signatures = {signature(r) for r in records_by_partition["search"][1:]}
        # Independent draws from finite choices may yield identical calendars.
        # Record rather than resample these chance coincidences.
        coincident_stress += sum(signature(r) in search_signatures
                                 for r in records_by_partition["stress"][1:])
    summary = {
        "job_size": size,
        "instances": len(paths),
        "source_splits": dict(splits),
        "base_seed": BASE_SEED,
        "search_calendars": counts["search"],
        "search_modified_calendars": counts["search_modified"],
        "stress_calendars": counts["stress"],
        "stress_modified_calendars": counts["stress_modified"],
        "distinct_modified_draw_seeds": len(all_seeds),
        "stress_draws_matching_a_search_calendar_by_chance": coincident_stress,
        "validation": "Passed: valid merged intervals, nominal coverage, unique seeds and scenario counts.",
        "note": "Synthetic disruption assumptions, not observed breakdowns. Load search only during optimisation; stress only after search results are frozen. Independently drawn calendars can coincide.",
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
