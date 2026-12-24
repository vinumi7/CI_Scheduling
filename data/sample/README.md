# Temporary synthetic dataset

This is a manually constructed, fictional ten-job, three-machine instance for
development and correctness testing only. It is not from the Mendeley benchmark,
not a real factory record, and not suitable by itself for training Random Forest
or evaluating generalisation.

- jobs.csv: one row per job. Times are abstract time units. A blank processing
  time means the machine is ineligible; positive times mean eligible.
- downtime.csv: one row per machine unavailability interval, half-open [start,end).
- weight: positive priority multiplier used for weighted tardiness.

Replace or supplement these files after the dataset decision. Keep the original
source, documented transformation, licence and instance IDs for the final data.
