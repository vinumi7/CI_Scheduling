# CI Scheduling — Version 2 derived benchmark

Source: Xu, Liping (2025), *Instance data and solution details*, Mendeley Data,
V2. DOI: https://doi.org/10.17632/7stfkg3fvg.2. Source license: CC BY 4.0
(https://creativecommons.org/licenses/by/4.0/).

The unchanged source archive is `Instance data and solution details.zip`.
SHA-256: `8e66aa484f7cbeb6d5ee584437f0ddb069f75d7d245ae8eb774e73a9dc85fb4b`.
The converter selects four-machine 10-, 30- and 50-job cases, retains machines
1–3 and labels jobs, machines and instances. Source release dates, due dates,
weights, original processing durations and retained downtime are preserved.

The original job sheet has five rows: duration, release time, due date,
weight, then four downtime interval counts (not a job feature). Availability
sheets have blocks of start, end and duration rows for four machines. Zero
is valid and blanks mean no interval. Source counts, durations and absence
of overlap are checked before conversion.

## Derived processing durations

The source supplies one processing duration per job, not a machine-dependent
processing matrix. In version 2, three distinct factors on the 0.0001 grid in
[0.8, 1.2] are assigned reproducibly to the same job using the base seed
20261225 and a per-job seed derived with SHA-256. The original duration is
retained as `processing_time`; the derived duration for each machine is the
original times its factor. Derived factors, seed and origin are saved.
Every retained machine is eligible (explicit modeling assumption).
Consequently the three-machine model is unrelated and derived, not a
reproduction of the original four-machine benchmark or its published results.

The converter creates 108 instances (36 per size), 3,240 job records,
324 machine records and 638 retained downtime intervals. Nine parameter
groups each have four repetitions for each size. The deterministic split
seed 20261224 assigns 22 development, seven validation and seven evaluation
instances per job size. This is a project split, not an official benchmark
split. Only 10-job instances enter the final experiment.

## Data files

- `data/processed/instances/*.json`: standalone job and machine data.
- `data/processed/jobs.csv`: source job attributes plus `p_M1`, `p_M2`, `p_M3`,
  machine factors, origin and derivation seed.
- `data/processed/machines.csv`: retained machines.
- `data/processed/downtime.csv`: retained original half-open [start,end) intervals.
- `data/processed/manifest.csv`: IDs, parameter groups, repetitions, splits,
  source paths and hashes.
- `data/processed/validation_summary.json`: validation counts, seed and archive hash.

## Joint uncertainty

`scripts/generate_scenarios.py` uses base seed 20261227 and distinct per-instance,
partition, severity, draw and uncertainty-type streams. Each 10-job instance
has 30 search scenarios (10 low, 10 moderate, 10 high) and 90 unseen scenarios
(30 each). Each scenario applies an independent uniform multiplier in
[0.85, 1.15] to each eligible job-machine duration, and generates additional
downtime around the retained nominal calendar. The nominal instance is not
part of either partition. There are 1,080 search and 3,240 unseen draws across
36 instances. The generator validates bounds, calendar coverage, nonoverlap,
counts and disjoint seeds; it found zero complete joint scenario duplicates
across partitions. Calendar coincidences alone can occur by chance.

Search files live in `data/scenarios/search/`, unseen files in
`data/scenarios/stress/`. Unseen files are exclusively for frozen-policy
evaluation. These modifications are synthetic assumptions, not empirical
breakdown or processing-time observations. The original solution workbooks
are not Random Forest training labels: labels come from exact evaluations
of candidate policies using the new objectives.

## Regenerate (separate copy only)

From a separate project root:

```sh
python scripts/prepare_dataset.py "data/raw/Instance data and solution details.zip" data/processed
python scripts/generate_scenarios.py --jobs 10
```

The primary project includes the processed files. Do not regenerate over the
submitted frozen data. The source license and attribution apply to the
benchmark materials; derived data are explicitly marked as modified.
