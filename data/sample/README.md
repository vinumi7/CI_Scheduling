# Synthetic decoder fixture

This manually constructed ten-job, three-machine instance is fictional.
It is retained for the small `main.py` demonstration and unit tests only.
It is not benchmark data and is not used to tune, train or evaluate the
final experiment.

- `jobs.csv`: job attributes and machine-specific processing durations.
  Blank duration means ineligible; positive duration means eligible.
- `downtime.csv`: half-open machine unavailability intervals [start,end).
- Weight: job priority multiplier used in total weighted tardiness.

Time units are abstract. The final experiment uses benchmark-derived
`data/processed/` and `data/scenarios/` instead.
