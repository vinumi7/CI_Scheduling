"""Run RF-assisted NSGA-II on development instances; save exact and prediction logs."""
import argparse
import json
from pathlib import Path
from src.benchmark import load_benchmark
from src.hybrid import run_hybrid
from run_nsga2 import write_csv


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--instance",default="t0p25_b1p5_m3_n10_r0")
    p.add_argument("--population",type=int,default=100)
    p.add_argument("--budget",type=int,default=10000)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--max-depth",type=int,default=None)
    p.add_argument("--data-dir",type=Path,default=Path("data"))
    p.add_argument("--output-dir",type=Path,default=Path("results/hybrid"))
    a=p.parse_args()
    benchmark=load_benchmark(a.instance,a.data_dir)
    if benchmark.split!="development":
        p.error("This runner is restricted to development instances.")
    out=a.output_dir/f"{a.instance}_p{a.population}_b{a.budget}_s{a.seed}_depth{a.max_depth}"
    if out.exists():
        p.error(f"Output already exists: {out}. Choose a new output directory or seed.")
    h=run_hybrid(benchmark,a.population,a.budget,a.seed,max_depth=a.max_depth)
    r=h.run
    instance=benchmark.scenarios[0][1]
    def row(ind):
        return dict(evaluation=ind.evaluation,generation=ind.generation,
            order=json.dumps(ind.chromosome.order),
            assignment=json.dumps(ind.chromosome.assignment(instance),sort_keys=True),
            makespan=ind.objectives[0],weighted_tardiness=ind.objectives[1],
            direct_waiting=ind.objectives[2])
    out.mkdir(parents=True)
    write_csv(out/"evaluated_archive.csv",[row(i) for i in r.archive])
    write_csv(out/"pareto_front.csv",[row(i) for i in r.pareto])
    write_csv(out/"history.csv",r.history)
    write_csv(out/"training_archive.csv",[
        {**row(i),**dict(zip(h.feature_names,f))} for i,f in zip(r.archive,h.features)])
    if h.screening_log:
        write_csv(out/"screening_log.csv",[
            {**x,"order":json.dumps(x["order"]),"machines":json.dumps(x["machines"])}
            for x in h.screening_log])
    else:
        (out/"screening_log.csv").write_text("generation,proposal,selection\n")
    (out/"model_updates.json").write_text(json.dumps(h.model_updates,indent=2)+"\n")
    s=[x for x in r.history if x["mode"]=="screened"]
    summary=dict(algorithm="RF-assisted NSGA-II",instance=a.instance,split=benchmark.split,
        seed=a.seed,population_size=a.population,evaluation_budget=a.budget,
        exact_evaluations=len(r.archive),scenario_decodes=7*len(r.archive),pareto_policies=len(r.pareto),
        unique_pareto_objective_vectors=len({i.objectives for i in r.pareto}),
        attempted_proposals=r.stats.attempted,duplicate_proposals=r.stats.duplicates,
        random_fallback_attempts=r.stats.random_fallback_attempts,
        warmup_evaluations=sum(i.generation<=5 for i in r.archive),
        screened_generations=len(s),predicted_candidates=sum(x["candidate_pool"] for x in s),
        predicted_selected=sum(x["predicted_selected"] for x in s),
        exploration_selected=sum(x["exploration_selected"] for x in s),
        successful_model_fits=sum(x["status"]=="ok" for x in h.model_updates),
        fallback_generations=sum(x["mode"].startswith("fallback") for x in r.history),
        trees_per_objective=200,min_samples_leaf=2,max_depth=a.max_depth,
        features=len(h.feature_names),runtime_seconds=r.seconds,
        note="Development-only optimisation, not a final comparative result.")
    (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2))
    print(f"Saved results to {out}")


if __name__=="__main__":
    main()
