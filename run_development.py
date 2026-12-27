"""Development-only Version 2 method comparison; no tuning or final claims."""
import argparse
import csv
import json
from pathlib import Path
from src.benchmark import load_benchmark
from src.experiments import METHODS, run_method, summarize
from src.metrics import objective_bounds, REFERENCE
from src.objectives import OBJECTIVE_NAMES


def write_csv(path, rows):
    rows=list(rows)
    if not rows:
        path.write_text("",encoding="utf-8")
        return
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader()
        w.writerows(rows)


def policy_row(ind,instance):
    return dict(evaluation=ind.evaluation,generation=ind.generation,
        completed_seconds=ind.completed_seconds,order=json.dumps(ind.chromosome.order),
        assignment=json.dumps(ind.chromosome.assignment(instance),sort_keys=True),
        **dict(zip(OBJECTIVE_NAMES,ind.objectives)))


def save_run(out, benchmark, run, aux, summary):
    out.mkdir(parents=True,exist_ok=False)
    write_csv(out/"evaluated_archive.csv", [policy_row(p,benchmark.nominal) for p in run.archive])
    write_csv(out/"pareto_front.csv", [policy_row(p,benchmark.nominal) for p in run.comparison_pareto])
    write_csv(out/"history.csv", run.history)
    if aux is not None:
        write_csv(out/"screening_log.csv", [{**r,"order":json.dumps(r["order"]),
            "machines":json.dumps(r["machines"])} for r in aux.screening_log])
        (out/"model_updates.json").write_text(json.dumps(aux.model_updates,indent=2)+"\n")
        if aux.features:
            write_csv(out/"training_archive.csv", [{**policy_row(p,benchmark.nominal),
                **dict(zip(aux.feature_names,f))} for p,f in zip(run.archive,aux.features)])
    (out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")


def main(default_methods=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--instance",default="t0p25_b1p5_m3_n10_r0")
    p.add_argument("--method",choices=METHODS,action="append")
    p.add_argument("--population",type=int,default=60)
    cap=p.add_mutually_exclusive_group()
    cap.add_argument("--budget",type=int)
    cap.add_argument("--time-limit",type=float)
    p.add_argument("--seed",type=int,default=31415)
    p.add_argument("--mutation-rate",type=float,default=0.1)
    p.add_argument("--swap-probability",type=float,default=0.20)
    p.add_argument("--pool-multiplier",type=int,default=3)
    p.add_argument("--trees",type=int,default=200)
    p.add_argument("--max-depth",type=int,default=None)
    p.add_argument("--data-dir",type=Path,default=Path("data"))
    p.add_argument("--output-dir",type=Path,default=Path("results/v2/development"))
    a=p.parse_args()
    benchmark=load_benchmark(a.instance,a.data_dir)
    if benchmark.split!="development":
        p.error("This runner refuses validation and evaluation instances")
    methods=a.method or default_methods or list(METHODS)
    if len(set(methods))!=len(methods):
        p.error("Duplicate methods")
    budget=None if a.time_limit is not None else (a.budget if a.budget is not None else 420)
    tag=f"b{budget}" if a.time_limit is None else f"t{a.time_limit:g}"
    out=a.output_dir/f"{a.instance}_p{a.population}_{tag}_s{a.seed}_m{a.mutation_rate:g}_swap{a.swap_probability:g}_pool{a.pool_multiplier}_trees{a.trees}_depth{a.max_depth}"
    if out.exists():
        p.error(f"Output exists: {out}; choose another seed/output directory")
    config=dict(schema_version=2,instance=a.instance,split=benchmark.split,methods=methods,seed=a.seed,
      population_size=a.population,budget=budget,time_limit_seconds=a.time_limit,
      mutation_rate=a.mutation_rate,swap_probability=a.swap_probability,pool_multiplier=a.pool_multiplier,
      trees=a.trees,max_depth=a.max_depth,search_scenarios=30,objective_names=OBJECTIVE_NAMES,
      bounds=objective_bounds(benchmark),hypervolume_reference=REFERENCE,
      note="Development smoke test only; settings not tuned/frozen.")
    out.mkdir(parents=True)
    (out/"config.json").write_text(json.dumps(config,indent=2)+"\n")
    rows=[]
    for method in methods:
        print(f"Running {method}...",flush=True)
        run,aux=run_method(benchmark,method,a.population,budget,a.seed,
            a.mutation_rate,a.swap_probability,a.pool_multiplier,a.trees,a.max_depth,a.time_limit)
        summary=summarize(benchmark,method,run,aux)
        save_run(out/method.replace(" ","_"),benchmark,run,aux,summary)
        rows.append(summary)
        print(json.dumps(summary,indent=2,allow_nan=False),flush=True)
    write_csv(out/"comparison.csv",rows)
    (out/"comparison.json").write_text(json.dumps(rows,indent=2,allow_nan=False)+"\n")
    print(f"Saved development comparison to {out}")


if __name__=="__main__":
    main()
