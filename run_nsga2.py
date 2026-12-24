"""Execute a development NSGA-II run and preserve actual evaluation records."""
import argparse
import csv
import json
from pathlib import Path

from src.benchmark import load_benchmark
from src.nsga2 import run_nsga2


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instance", default="t0p25_b1p5_m3_n10_r0")
    parser.add_argument("--population", type=int, default=100)
    parser.add_argument("--budget", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/nsga2"))
    args = parser.parse_args()
    benchmark = load_benchmark(args.instance, args.data_dir)
    if benchmark.split != "development":
        parser.error("This development runner refuses validation and final evaluation instances.")
    out = args.output_dir / f"{args.instance}_p{args.population}_b{args.budget}_s{args.seed}"
    if out.exists():
        parser.error(f"Output already exists: {out}. Choose another output directory or seed.")
    result = run_nsga2(benchmark, args.population, args.budget, args.seed)
    instance = benchmark.scenarios[0][1]
    def row(p):
        return {
            "evaluation": p.evaluation, "generation": p.generation,
            "order": json.dumps(p.chromosome.order),
            "assignment": json.dumps(p.chromosome.assignment(instance), sort_keys=True),
            "makespan": p.objectives[0], "weighted_tardiness": p.objectives[1],
            "direct_waiting": p.objectives[2],
        }
    out.mkdir(parents=True)
    write_csv(out / "evaluated_archive.csv", [row(p) for p in result.archive])
    write_csv(out / "pareto_front.csv", [row(p) for p in result.pareto])
    write_csv(out / "history.csv", result.history)
    summary = {
        "algorithm": "standard NSGA-II (explicit Python loop)",
        "instance": args.instance, "split": benchmark.split, "seed": args.seed,
        "population_size": args.population, "evaluation_budget": args.budget,
        "exact_evaluations": len(result.archive), "scenario_decodes": 7 * len(result.archive),
        "pareto_policies": len(result.pareto),
        "unique_pareto_objective_vectors": len({p.objectives for p in result.pareto}),
        "attempted_proposals": result.stats.attempted,
        "duplicate_proposals": result.stats.duplicates,
        "random_fallback_attempts": result.stats.random_fallback_attempts,
        "runtime_seconds": result.seconds,
        "crossover_probability": 0.90, "swap_probability": 0.20,
        "assignment_mutation_probability": 1 / len(instance.jobs),
        "note": "Development-only experimental optimisation output, not a final comparative result.",
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print(f"Saved results to {out}")


if __name__ == "__main__":
    main()
