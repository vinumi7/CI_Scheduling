"""Starter smoke test, not an optimised or experimental result."""
import argparse
from pathlib import Path

from src.data import load_instance
from src.scheduler import decode
from src.objectives import evaluate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path,
                        default=Path(__file__).parent / "data" / "sample")
    args = parser.parse_args()
    instance = load_instance(args.data)
    order = [job.job_id for job in instance.jobs]
    # Temporary fastest-processing-time assignments; not FIFO/EDD baseline.
    assignment = {job.job_id: min(job.processing, key=job.processing.get)
                  for job in instance.jobs}
    schedule = decode(instance, order, assignment)
    print("STARTER DEMO — provisional synthetic data; not optimisation results")
    print(f"Loaded {len(instance.jobs)} jobs and {len(instance.downtime)} machines")
    print(f"{'Job':<6}{'Machine':<9}{'Start':>8}{'End':>8}")
    for job in schedule:
        print(f"{job.job_id:<6}{job.machine:<9}{job.start:>8.1f}{job.end:>8.1f}")
    for name, value in zip(("Makespan", "Weighted tardiness",
                            "Direct downtime-induced waiting"), evaluate(schedule)):
        print(f"{name}: {value:.2f}")


if __name__ == "__main__":
    main()
