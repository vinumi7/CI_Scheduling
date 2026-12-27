# CI — Risk-aware production scheduling

CM4607 Computational Intelligence | Version 2 prototype

## Scope and objectives

Schedule ten non-preemptive jobs on three unrelated parallel machines. A policy
contains a job permutation and a machine assignment indexed by job, not by
position in the permutation. The decoder respects release times, eligibility,
machine capacity and unavailability intervals; due dates are soft.

Minimise three objectives on the same 30 search scenarios:

1. Mean makespan (maximum completion time per scenario).
2. Mean total weighted tardiness, where each job contributes its weight times
   max(0, completion time - due date).
3. Worst-10% total weighted tardiness: mean of the three largest scenario
   weighted-tardiness values (nine out of 90 for unseen final testing).

The nominal timetable is for display and is excluded from the scenario fitness.
The risk measure is an empirical tail mean, not a probability of failure.

Data come from Xu (2025), *Instance data and solution details*, Mendeley Data V2,
DOI https://doi.org/10.17632/7stfkg3fvg.2 (CC BY 4.0). The source has one
processing duration per job and four machines. This project retains three
machines and preserves source job attributes and retained nominal downtime.
Machine-specific durations use distinct derived factors in [0.8, 1.2].
Scenario processing factors are separately drawn in [0.85, 1.15] alongside
synthetic downtime. These are benchmark-derived instances, not original
benchmark solutions or measured real-world breakdowns. See
`data/raw/BENCHMARK_README.md` for provenance and seeds.

## Quick start: inspect the submitted results

Run commands from the project root (the folder containing `app.py`). The
reported experiment used Python 3.14.6 on macOS arm64. Use the recorded Python
version and pinned direct packages when possible. Other platforms may produce
different runtimes and have different package availability. The frozen
experiment's environment checks intentionally prevent incompatible resumes.

On macOS/Linux:

```sh
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python -m unittest discover -s tests -v
python run_benchmark.py
python -m streamlit run app.py
```

On Windows PowerShell (if the pinned packages are available for the platform):

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe run_benchmark.py
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open http://localhost:8501. The dashboard reads the submitted version 2 results
and does not require repeating the final experiment. Use **Results comparison**
for all six methods, either evaluation regime and either scenario set.
**Frozen policy explorer** shows saved search Pareto policies, their unchanged
unseen replay results and the timetable. **Development demonstration** runs only
on development instances and does not write final results. **Experiment protocol**
shows the frozen configuration.

`run_benchmark.py` tests feasibility using a fixed policy on a development
instance; its numbers are not optimisation results. `main.py` is a smaller
synthetic decoder demonstration. The unit suite includes synthetic protocol,
fitness, operator, integrity and dashboard-helper tests. It does not repeat the
full final benchmark. The original `compare_runs.py` is obsolete (version 1);
use `run_development.py` and the version 2 dashboard instead.

## Implemented methods

- FIFO and EDD: one deterministic dispatch policy per instance, each with an
  earliest-feasible-completion assignment rule.
- Random Search: random chromosomes, scored exactly.
- Plain NSGA-II: project implementation of non-dominated sorting, crowding,
  tournament selection, order crossover, machine crossover, mutation and
  elitist survivor selection. No pymoo dependency.
- Random Screening: expanded offspring pool, randomly selects candidates for
  exact evaluation; matched control for the RF screening strategy.
- RF-assisted NSGA-II (RF Screening): warm-up exact evaluations, then trains a
  multi-output Random Forest on exactly evaluated chromosomes in the current
  run. Predicts all three objectives from schedule features. After warm-up,
  builds an expanded offspring pool, selects 80% by predicted non-dominance and
  crowding and 20% by random exploration, then exactly evaluates every selected
  candidate. Retrains periodically. Predictions never replace exact fitness,
  and the search is not restricted to a pre-generated set of initial schedules.

## Validation and final-experiment protocol

Per problem size: 22 development, 7 validation and 7 evaluation instances.
The primary experiment uses ten jobs only. The data converter also generates
30- and 50-job instances; no final scalability claims are made.

Validation uses only the seven validation instances and search scenarios,
with seeds 27101 and 27102 and 2,000 exact fitness evaluations per run.
Stage A tests 3 population sizes x 3 machine mutation probabilities (126
runs); Stage B tests 3 pool multipliers x 2 screening methods (84 runs).
Stage B selects the pool using the equally weighted mean HV of both screening
methods. After validation, the configuration is frozen.

| Frozen setting | Value |
|---|---:|
| Population | 75 |
| Per-job machine mutation | 0.05 |
| Swap probability | 0.20 |
| Crossover probability | 0.90 |
| Pool multiplier | 3 |
| RF trees | 100 |
| Warm-up generations | 6 |
| Minimum training samples | 300 |
| RF retraining interval | 5 generations |
| RF exploitation fraction | 0.80 |
| Exact search budget | 2,000 |
| Equal-runtime cutoff | 4 seconds |
| Final seeds | 93101–93110 |

The time cutoff is the ceiling of the selected plain NSGA-II validation
median. Timed quality includes only policies whose exact fitness is complete
by that deadline. Actual elapsed time includes any operation ending after
the deadline; the eligible-evaluation count is reported separately.

On seven evaluation instances, four stochastic methods have ten paired seeds
per regime (280 runs per regime), plus 14 deterministic reference searches
reused in both regimes: 574 actual search runs. One exact fitness call means
30 scenario decodes. All search Pareto policy sets are frozen before replay
on 90 independent unseen scenarios. No tuning or policy optimisation on the
unseen set is permitted.

Hypervolume uses identical input-only normalisation bounds across methods
within each instance and scenario partition, reference (1.1, 1.1, 1.1).
Do not compare raw search HV directly with unseen HV as partition bounds
differ. Componentwise objective minima can belong to different policies.
The compromise policy is chosen by distance to the normalized ideal on search
only and then replayed unchanged. RF prediction MAE is computed from
predictions made before exact evaluation of selected search candidates;
it is not independent unseen-test prediction error. Paired bootstrap intervals
resample seven instance clusters, not 70 independent observations.

## Measured results and limitations

The submitted `results/v2/final/jobs10_b2000/final_summary.json` records
1,164,221 exact search evaluations, 34,926,630 search scenario decodes,
4,202 frozen policy replays and 378,180 unseen scenario decodes.

| Method | Unseen HV, equal evaluations | Unseen HV, equal runtime |
|---|---:|---:|
| FIFO | 0.6893 | 0.6893 |
| EDD | 0.7139 | 0.7139 |
| Random Search | 0.7595 | 0.7628 |
| NSGA-II | 0.7874 | 0.7894 |
| Random Screening | 0.7883 | 0.7898 |
| RF Screening | 0.7910 | 0.7791 |

RF modestly improves equal-evaluation quality including over random screening,
but mean search time is 32.53 s versus 3.12 s for plain NSGA-II (10.44x).
RF does not win under the four-second cutoff. This is a trade-off, not a claim
of universal superiority. Limitations include seven evaluation instances, ten
jobs, three machines, synthetic uncertainty, and hardware-dependent runtimes.
No larger-scale performance claims or field validation are made.

## Reproduce experiments (optional; use a separate project copy)

The supplied results are the original measured results, not generated on
dashboard launch. **Do not overwrite, regenerate data in, or retune the submitted
frozen experiment.** To reproduce from raw inputs, work in a separate folder
with the submitted source and raw archive, but without its `results/v2`
folder. Reproduction is intended to test the protocol; wall-clock results
and even the validation-selected cutoff can differ on different machines.
Keep a new run's validation freeze internally consistent with its code, data
and environment. Exact hashes are checked before a final run or resume.

```sh
python scripts/prepare_dataset.py "data/raw/Instance data and solution details.zip" data/processed
python scripts/generate_scenarios.py --jobs 10
python -m unittest discover -s tests -v
python run_benchmark.py
python run_development.py --budget 420 --population 60 --seed 31415 --trees 4
python run_validation.py --plan-only
python run_validation.py
python run_final_experiments.py --plan-only
python run_final_experiments.py
python run_stress_tests.py
```

The optional development experiment is separate from validation; its results
cannot choose final settings. `run_validation.py --smoke` is a separate small
pipeline check and cannot freeze final settings. Full validation and final
runs can take substantial time. If interrupted, use a matching runner with
`--resume` and the same configuration/environment/output directories.
Never resume using modified inputs or source. Never inspect unseen outcomes
to choose settings. If the completed final directory exists, the runners
intentionally refuse to overwrite it.

## Project map

- `scripts/prepare_dataset.py`, `scripts/generate_scenarios.py`: conversion and
  joint scenario generation.
- `src/data.py`, `src/benchmark.py`, `src/scheduler.py`: loaders and decoder.
- `src/chromosome.py`, `src/nsga2.py`, `src/hybrid.py`: genetic operators and search.
- `src/objectives.py`, `src/fitness.py`, `src/metrics.py`: scenario fitness,
  constraints, common bounds, hypervolume and dispatch.
- `src/rf_surrogate.py`: features and Random Forest predictions.
- `src/experiments.py`, `src/protocol.py`, `src/final_protocol.py`,
  `src/final_summary.py`: shared method runner, integrity and reporting.
- `run_development.py`, `run_validation.py`, `run_final_experiments.py`,
  `run_stress_tests.py`: separate experiment stages.
- `app.py`, `dashboard_helpers.py`: interactive read-only final data presentation
  and development-only demonstration.
- `tests/`: standard-library unittest suite.
- `results/v2/validation/jobs10_b2000/`: plan, rankings, checkpointed validation
  runs and frozen configuration.
- `results/v2/final/jobs10_b2000/`: plans, search freeze, search checkpoints and
  compressed archives, unseen policy results, aggregate CSVs and final JSON.

## Dependency recording and reproducibility

`requirements.txt` pins the seven direct packages as installed on the working
experiment/dashboard environment: NumPy, SciPy, scikit-learn, openpyxl, pandas,
Matplotlib and Streamlit. Python's standard library provides the other
modules, including unittest. Transitive packages are resolved by pip;
a clean installation should record its resolved environment separately.
`scripts/pin_requirements.py` is a maintenance helper: it reads the original
frozen settings, validates the recorded Python and computational dependency
versions and writes the seven direct package pins from the current interpreter.
Do not run it in a different environment to change the submission pins.
It installs nothing and does not modify the frozen files.

## Credits and submission

Source benchmark credited to Liping Xu under CC BY 4.0; derived data and
synthetic uncertainty are documented above. ChatGPT and Claude were used for
implementation and methodological assistance; verify the detailed AI-use
declaration against the course guidance and actual use before submission.
The final experiment files were produced by running the implementation on the
student's machine. Keep the full report separate as PDF. Submit source,
permitted raw data and derived inputs, pinned requirements, tests, and the
version 2 measured results. Exclude virtual environments, Git metadata,
credentials, caches, obsolete version 1 results and obsolete comparison
scripts. Retain the original Git history in the development repository.
