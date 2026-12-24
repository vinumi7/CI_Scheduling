# CI Scheduling — derived benchmark dataset

Source: Xu, Liping (2025), *Instance data and solution details*, Mendeley Data, V2.
DOI: https://doi.org/10.17632/7stfkg3fvg.2. Source license: CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).
This package adapts the uploaded archive by selecting 10-, 30- and 50-job cases, retaining machines 1–3, assigning stable job/machine IDs, and converting the original headerless workbooks into labelled CSV and JSON. The original archive is not changed. No original job processing duration, release time, due date, weight or retained downtime value is altered.

## Important model interpretation

The original job sheet has exactly five rows. Rows 1–4 each have one value per job: processing duration, release time, due date and weight. Row 5 contains the original four machines' downtime interval counts, not an additional job feature. The availability workbook has three blocks of four rows: interval starts, ends, and durations. Blank cells mean no interval. Zero is a valid time, not a missing value.

There is only one processing duration per job, not a 4-machine processing-time matrix. The source-preserving model is **identical parallel machines with distinct availability calendars**. In JSON and CSV, each retained machine receives the same original job duration. The assumption that every retained machine is eligible is explicit, because no eligibility matrix is supplied. If unrelated-machine durations are required, obtain a suitable benchmark or make a separately labelled synthetic extension; do not present it as original data.

The original problem was defined with four machines; these are **derived** three-machine instances, not reproductions of published solutions. The old aggregate solution workbooks are not training labels for the new objective vector. Random Forest labels must arise from full evaluations of chromosomes in the NSGA-II implementation.

## Contents

- `data/instances/*.json`: 108 standalone instances, including jobs, three machine calendars, source file paths and hashes.
- `data/jobs.csv`: 3,240 job records, including the original processing time and the same duration exposed separately for M1–M3 for compatibility with matrix-based decoders.
- `data/machines.csv`: 324 machine records, including machines with zero unavailable periods.
- `data/downtime.csv`: 638 retained original downtime intervals; each interval is [start, end); duration = end − start.
- `data/manifest.csv`: instance IDs, source parameter groups and repetition numbers, proposed split, source workbook paths and hashes, interval counts.
- `data/validation_summary.json`: archive hash and validation totals.
- `prepare_dataset.py`: reproducible conversion script; requires Python 3 and openpyxl.

Each size includes 9 parameter combinations × 4 repetitions = 36 independent source instance pairs. The archive itself contains 720 relevant input workbooks, organised as 360 job/calendar pairs. The online dataset description calls these 720 experimental instances; this package counts matched pairs as individual scheduling instances. The selected subset uses 216 workbooks.

For each size, the deterministic split seed 20261224 assigns 22 development, 7 validation and 7 final evaluation cases (approximately 60/20/20). The design balances the nine source groups as far as the small group size permits; four groups lack either a validation or evaluation example. This partition is proposed, not an official benchmark split, and should be frozen before optimisation. It produces 66 development, 21 validation and 21 evaluation instances across all sizes. Start the primary implementation with 10 jobs; the 30/50-job cases are scalability extensions.

No new risk calendars are included: generate these from the retained nominal calendars using the report's reproducible scenario generator. Keep search calendars and independent stress calendars separate. Do not use evaluation outcomes to tune either method.

## Regenerate

```bash
python -m pip install openpyxl
python prepare_dataset.py "Instance data and solution details.zip" regenerated_data
```

Use a fresh output directory. The script checks source file pairing, row shapes, positive processing times, nonnegative job values, declared interval counts, interval boundaries, duration arithmetic and non-overlap. It preserves original time units.

## Load a single instance

```python
import json
from pathlib import Path
instance = json.loads(Path("data/instances/t0p25_b1p5_m3_n10_r0.json").read_text())
jobs = instance["jobs"]
machines = instance["machines"]
```

Use a job's `processing_times[machine_id]` and a machine's `unavailable_intervals` in the decoder. Due dates remain soft; some orders may be intrinsically late due to release and processing times. Empty calendar lists mean no scheduled unavailability. All generated JSON and CSV files represent input data, not simulation findings.
