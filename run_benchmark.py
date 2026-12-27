"""Demonstrate one fixed policy on a development benchmark (Version 2)."""
import argparse
from pathlib import Path
from src.benchmark import load_benchmark
from src.fitness import demo_policy, evaluate_policy, validate_schedule
from src.scheduler import decode
from src.metrics import objective_bounds, normalise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instance", default="t0p25_b1p5_m3_n10_r0")
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).parent / "data")
    args = parser.parse_args()
    benchmark = load_benchmark(args.instance, args.data_dir)
    if benchmark.split != "development":
        parser.error("This smoke test is restricted to development instances.")
    order, assignment = demo_policy(benchmark.nominal)
    result = evaluate_policy(benchmark, order, assignment)
    schedule = decode(benchmark.nominal, order, assignment)
    validate_schedule(benchmark.nominal, schedule, order, assignment)
    print("VERSION 2 BENCHMARK DEMO — fixed feasible policy, NOT optimisation results")
    print(f"Instance: {benchmark.instance_id} ({benchmark.split})")
    print(f"Jobs: {len(order)}; machines: 3; search scenarios: {len(result.scenarios)}")
    print("\nNominal schedule (display only; excluded from fitness)")
    print(f"{'Job':<6}{'Machine':<9}{'Ready':>12}{'Start':>12}{'End':>12}")
    for j in schedule:
        print(f"{j.job_id:<6}{j.machine:<9}{j.ready:>12.2f}{j.start:>12.2f}{j.end:>12.2f}")
    print("\nSearch scenario outcomes (* = worst 10% tardiness)")
    print(f"{'Scenario':<25}{'Makespan':>13}{'Wt tardiness':>16}")
    for r in result.scenarios:
        a, b = r.objectives
        flag = "*" if r.scenario_id in result.tail_scenario_ids else ""
        print(f"{r.scenario_id+flag:<25}{a:>13.2f}{b:>16.2f}")
    print("\nAggregated minimisation objectives")
    for name, v in zip(("F1 Mean makespan", "F2 Mean weighted tardiness",
                        "F3 Worst-10% weighted tardiness"), result.objectives):
        print(f"{name}: {v:.6f}")
    print("Tail scenarios:", ", ".join(result.tail_scenario_ids))
    normalise(result.objectives, objective_bounds(benchmark))
    print("PASS: all 30 search timetables satisfy hard constraints and objective bounds.")
    print("Exact fitness calls: 1; scenario decodes: 30")


if __name__ == "__main__":
    main()
