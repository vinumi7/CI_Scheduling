"""Pre-final validation sweep: select RF depth and freeze a matched experiment plan."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, median

from src.benchmark import load_benchmark
from src.hybrid import run_hybrid
from src.nsga2 import run_nsga2
from src.metrics import objective_bounds, normalise, hypervolume, REFERENCE
from run_nsga2 import write_csv

DEPTHS = (12, None)
FINAL_SEEDS = tuple(range(201, 211))


def hash_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_json(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def run_row(benchmark, result, method, depth, seed):
    bounds = objective_bounds(benchmark)
    front = {normalise(p.objectives, bounds) for p in result.pareto}
    return dict(instance=benchmark.instance_id, method=method,
                max_depth="unrestricted" if method=="hybrid" and depth is None else depth,
                seed=seed, exact_evaluations=len(result.archive),
                scenario_decodes=7*len(result.archive),
                hypervolume=hypervolume(front), runtime_seconds=result.seconds,
                best_makespan=min(p.objectives[0] for p in result.pareto),
                best_weighted_tardiness=min(p.objectives[1] for p in result.pareto),
                best_direct_waiting=min(p.objectives[2] for p in result.pareto),
                nondominated_objective_vectors=len(front),
                attempted_proposals=result.stats.attempted,
                duplicate_proposals=result.stats.duplicates)


def save_archive(folder, result, instance):
    folder.mkdir(parents=True, exist_ok=True)
    write_csv(folder/"evaluated_archive.csv", [
        dict(evaluation=p.evaluation, generation=p.generation,
             order=json.dumps(p.chromosome.order),
             assignment=json.dumps(p.chromosome.assignment(instance),sort_keys=True),
             makespan=p.objectives[0],weighted_tardiness=p.objectives[1],
             direct_waiting=p.objectives[2]) for p in result.archive])
    write_csv(folder/"history.csv",result.history)


def validate_case(benchmark, population, budget, seed, folder, trees=200):
    """One paired validation case; no final or independent stress calendars."""
    if benchmark.split!="validation":
        raise ValueError("Only validation cases may tune the model")
    instance=benchmark.scenarios[0][1]
    print(f"  Standard NSGA-II: {benchmark.instance_id}",flush=True)
    base=run_nsga2(benchmark,population,budget,seed)
    rows=[run_row(benchmark,base,"nsga2",None,seed)]
    save_archive(folder/"nsga2",base,instance)
    for depth in DEPTHS:
        print(f"  Hybrid: depth={depth} (training forests...)",flush=True)
        h=run_hybrid(benchmark,population,budget,seed,trees=trees,max_depth=depth)
        r=h.run
        warmup=sum(p.generation<=5 for p in r.archive)
        if r.archive[:warmup]!=base.archive[:warmup]:
            raise ValueError("Paired warm-up mismatch")
        if len(r.archive)!=budget or len(base.archive)!=budget:
            raise ValueError("Evaluation budget mismatch")
        if not any(x["mode"]=="screened" for x in r.history):
            raise ValueError("No screened generations; cannot validate RF")
        row=run_row(benchmark,r,"hybrid",depth,seed)
        rows.append(row)
        save_archive(folder/f"hybrid_depth{depth}",r,instance)
        atomic_json(folder/f"hybrid_depth{depth}"/"model_updates.json",h.model_updates)
        print(f"    HV={row['hypervolume']:.6f}; runtime={r.seconds:.2f}s",flush=True)
    return rows


def choose_depth(rows):
    """Maximise validation mean HV. If an exact tie, prefer lower mean runtime."""
    stats=[]
    for depth in DEPTHS:
        label="unrestricted" if depth is None else depth
        matching=[r for r in rows if r["method"]=="hybrid" and r["max_depth"]==label]
        if not matching:
            raise ValueError(f"Missing validation results for depth {depth}")
        stats.append(dict(max_depth=depth,mean_hypervolume=mean(r["hypervolume"] for r in matching),
                          mean_runtime_seconds=mean(r["runtime_seconds"] for r in matching)))
    winner=max(stats,key=lambda r:(r["mean_hypervolume"],-r["mean_runtime_seconds"]))
    return winner["max_depth"],stats


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs",type=int,choices=(10,30,50),default=10)
    p.add_argument("--population",type=int,default=100)
    p.add_argument("--budget",type=int,default=2000)
    p.add_argument("--seed",type=int,default=101)
    p.add_argument("--data-dir",type=Path,default=Path("data"))
    p.add_argument("--output-dir",type=Path,default=None)
    a=p.parse_args()
    if a.population<2 or a.budget<=max(6*a.population,((300+a.population-1)//a.population)*a.population):
        p.error("Budget must allow RF screening after the complete warm-up")
    manifest=a.data_dir/"processed"/"manifest.csv"
    with manifest.open(newline="",encoding="utf-8") as f:
        records=[r for r in csv.DictReader(f) if int(r["num_jobs"])==a.jobs]
    ids=sorted(r["instance_id"] for r in records if r["split"]=="validation")
    final_ids=sorted(r["instance_id"] for r in records if r["split"]=="evaluation")
    if len(ids)!=7 or len(final_ids)!=7:
        raise ValueError("Expected seven validation and seven evaluation instances")
    if set(ids)&set(final_ids):
        raise ValueError("Partitions overlap")
    out=a.output_dir or Path(f"results/validation/jobs{a.jobs}_p{a.population}_b{a.budget}_s{a.seed}")
    out.mkdir(parents=True,exist_ok=True)
    plan=dict(jobs=a.jobs,population=a.population,budget=a.budget,validation_seed=a.seed,
              validation_ids=ids,evaluation_ids=final_ids,depth_candidates=list(DEPTHS),
              trees_per_objective=200,min_samples_leaf=2,screening_exploit_fraction=.8,
              initial_warmup_generations=5,retrain_every_screened_generations=5,
              proposed_final_seeds=list(FINAL_SEEDS),normalised_reference=list(REFERENCE),
              manifest_sha256=hash_file(manifest),
              validation_search_sha256={i:hash_file(a.data_dir/"scenarios"/"search"/f"{i}.json")
                                        for i in ids})
    plan_file=out/"validation_plan.json"
    if plan_file.exists() and json.loads(plan_file.read_text())!=plan:
        raise ValueError("Existing validation plan differs. Use a fresh output folder.")
    atomic_json(plan_file,plan)
    rows=[]
    for k,ident in enumerate(ids,1):
        folder=out/"cases"/ident
        folder.mkdir(parents=True,exist_ok=True)
        result_file=folder/"complete.json"
        if result_file.exists():
            print(f"[{k}/7] Resuming: {ident} already complete.",flush=True)
            case=json.loads(result_file.read_text())
        else:
            print(f"[{k}/7] Validating {ident}",flush=True)
            b=load_benchmark(ident,a.data_dir)
            case=validate_case(b,a.population,a.budget,a.seed,folder)
            atomic_json(result_file,case)
        if len(case)!=3 or any(r["instance"]!=ident or r["exact_evaluations"]!=a.budget
                               for r in case):
            raise ValueError("Incomplete or mismatched cached case")
        rows.extend(case)
    write_csv(out/"validation_runs.csv",rows)
    chosen,stats=choose_depth(rows)
    threshold=median(r["hypervolume"] for r in rows if r["method"]=="nsga2")
    config={**plan,"chosen_max_depth":chosen,"depth_selection_results":stats,
            "hypervolume_target":threshold,
            "target_rule":"Median final standard NSGA-II hypervolume across validation instances",
            "depth_rule":"Highest mean validation hypervolume; exact tie uses lower mean runtime",
            "status":"validation_complete_proposed_final_plan",
            "note":"2,000-evaluation default is a computationally reduced budget. Final evaluation and stress testing not performed by this script."}
    atomic_json(out/"validation_summary.json",config)
    print(json.dumps(config,indent=2))
    print(f"Validation complete: {out}",flush=True)


if __name__=="__main__":
    main()
