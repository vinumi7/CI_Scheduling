# CI — Risk-aware production scheduling

CM4607 Computational Intelligence | Starter milestone

## Project scope
- Three unrelated parallel machines; ten non-preemptive jobs per instance.
- Minimise makespan, total weighted tardiness and direct downtime-induced waiting.
- Planned hybrid: Random Forest provides 20% of the initial NSGA-II population;
  80% is randomly generated. It does not remove jobs or restrict later search.

## What works now
This starter validates a provisional synthetic CSV instance, decodes a fixed
job order and machine assignment, computes all three nominal objectives, and
runs basic correctness tests. The example is not an optimised schedule.

## Run in VS Code
Open this extracted folder (the one containing main.py). Open Terminal > New Terminal.
Python 3.10 or newer is needed.

macOS/Linux:
```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py
python -m unittest discover -s tests -v
```

Windows PowerShell:
```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Git setup (one time)
If Git is installed and the directory is not already a repository:
```sh
git init -b main
git add .
git commit -m "Initialize scheduling project and starter decoder"
```
If Git requests your identity, configure your own name and GitHub email.
Create an empty private repository on GitHub; do not initialise it with another
README or gitignore. Copy its own HTTPS URL, then:
```sh
git remote add origin YOUR_REPOSITORY_URL
git push -u origin main
```
Replace YOUR_REPOSITORY_URL with the actual URL. For an existing repository,
clone it instead and copy these starter files into that clone; do not create
another nested Git repository.

## Maintain real development history
After completing and testing each milestone:
```sh
git status
git diff
git add path/to/changed_file.py
git commit -m "Describe the actual completed change"
git push
```
Use actual filenames; add multiple related files when appropriate. Run tests
before committing. Keep the repository private unless the course requires
otherwise. Do not commit credentials, virtual environments, or restricted data.
Record AI assistance transparently as required by the assessment.

## Subsequent milestones (not implemented yet)
1. Finalise dataset and add provenance, multiple instances, and train/validation/test split.
2. Expand schedule validation and baseline testing; implement FIFO and EDD with
   the same greedy earliest-feasible-completion assignment rule.
3. Add controlled disruption scenarios and risk-averaged fitness.
4. Add standard NSGA-II with a job permutation and job-indexed machine assignment.
5. Generate teacher schedules on training instances only and train Random Forest.
6. Add hybrid NSGA-II seeding and equal-budget comparisons.
7. Measure held-out results, Pareto trade-offs, convergence, and runtime.
8. Add optional Streamlit dashboard and update report.

The sample dataset is fictional. No ML training, optimisation, or held-out
evaluation has been completed. Do not submit the starter as final coursework.

## Final coursework packaging
Submit software (ZIP or single software file) separately from the report PDF.
Ensure the final software ZIP contains reproducible source, permitted datasets
or retrieval instructions, dependencies, run instructions, tests and relevant
results. Exclude .git, .venv, credentials and temporary caches. Retain the
actual Git history in your repository.
