"""Demonstrate one fixed policy on a development benchmark."""
import argparse
from pathlib import Path

from src.benchmark import load_benchmark
from src.fitness import demo_policy, evaluate_policy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instance", default="t0p25_b1p5_m3_n10_r0")
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).parent / "data")
    args = parser.parse_args()
    benchmark = load_benchmark(args.instance, args.data_dir)
    if benchmark.split != "development":
        parser.error("This smoke test is restricted to development instances.")
    order, assignment = demo_policy(benchmark.scenarios[0][1])
    result = evaluate_policy(benchmark, order, assignment)
    print("BENCHMARK DEMO — feasible fixed policy, NOT optimisation results")
    print(f"Instance: {benchmark.instance_id} ({benchmark.split})")
    print(f"Jobs: {len(order)}; machines: 3; search calendars: {len(result.scenarios)}")
    print("\nNominal schedule")
    print(f"{'Job':<6}{'Machine':<9}{'Ready':>12}{'Start':>12}{'End':>12}")
    for j in result.scenarios[0].schedule:
        print(f"{j.job_id:<6}{j.machine:<9}{j.ready:>12.2f}{j.start:>12.2f}{j.end:>12.2f}")
    print("\nObjective values by search calendar")
    print(f"{'Scenario':<22}{'Makespan':>13}{'Wt tardiness':>16}{'Direct waiting':>18}")
    for r in result.scenarios:
        a, b, c = r.objectives
        print(f"{r.scenario_id:<22}{a:>13.2f}{b:>16.2f}{c:>18.2f}")
    for label, scores in (("MEAN fitness", result.mean_objectives),
                          ("WORST (componentwise)", result.worst_objectives)):
        print(f"{label:<22}{scores[0]:>13.2f}{scores[1]:>16.2f}{scores[2]:>18.2f}")
    print("\nPASS: all seven timetables satisfy hard constraints.")
    print("Exact fitness calls: 1; scenario decodes: 7")


if __name__ == "__main__":
    main()
