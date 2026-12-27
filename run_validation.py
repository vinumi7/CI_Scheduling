"""Version 2 validation-only tuning. Checkpoint every run and freeze once complete.

Stage A: population and assignment-mutation rate on plain NSGA-II.
Stage B: shared candidate-pool multiplier on matched random and RF screening.
No development or evaluation outcomes enter the selection criterion.
"""
import argparse
from collections import defaultdict
from itertools import product
from math import ceil, isfinite
from pathlib import Path
from statistics import mean, median, pstdev

from run_development import policy_row, write_csv
from src.benchmark import load_benchmark
from src.experiments import run_method, summarize
from src.metrics import REFERENCE
from src.objectives import OBJECTIVE_NAMES
from src.protocol import (SCHEMA_VERSION, atomic_json, core_hashes, environment,
                          file_hash, input_hashes, object_hash, read_json, split_ids)

ROOT=Path(__file__).resolve().parent
VALIDATION_SEEDS=(27101,27102)
FINAL_SEEDS=tuple(range(93101,93111))
POPULATIONS=(50,75,100)
MUTATIONS=(0.05,0.10,0.20)
POOLS=(2,3,4)
BUDGET=2000
TREES=100
SWAP=0.20
MAX_DEPTH=None
SCREENERS=("Random Screening","RF Screening")


def build_plan(data_dir, smoke=False, project_root=ROOT):
    splits=split_ids(data_dir)
    validation=splits["validation"][:1] if smoke else splits["validation"]
    seeds=[27101] if smoke else list(VALIDATION_SEEDS)
    pops=[50,60] if smoke else list(POPULATIONS)
    mutations=[0.10] if smoke else list(MUTATIONS)
    pools=[2,3] if smoke else list(POOLS)
    cases=len(validation)*len(seeds)
    return dict(schema_version=SCHEMA_VERSION, smoke=smoke, num_jobs=10,num_machines=3,
        validation_instances=validation, evaluation_instances=splits["evaluation"],
        validation_seeds=seeds, final_seeds=list(FINAL_SEEDS),
        population_grid=pops, mutation_grid=mutations, pool_grid=pools,
        evaluation_budget=420 if smoke else BUDGET, trees=4 if smoke else TREES,
        max_depth=MAX_DEPTH, swap_probability=SWAP, search_scenarios=30, unseen_scenarios=90,
        objective_names=list(OBJECTIVE_NAMES), hypervolume_reference=list(REFERENCE),
        fixed_method_parameters={"crossover_probability":0.9,"warmup_generations":6,
            "minimum_training":300,"retrain_every":5,"rf_exploitation_fraction":0.8,
            "rf_min_samples_leaf":2},
        planned_stage_a_runs=cases*len(pops)*len(mutations),
        planned_stage_b_runs=cases*len(pools)*len(SCREENERS),
        stage_a_rule="max mean validation hypervolume for plain NSGA-II; tie: smaller population then mutation",
        stage_b_rule="max equally weighted mean validation hypervolume of random and RF screening; tie: smaller pool",
        time_limit_rule="max(1, ceil(median runtime of selected NSGA-II validation runs at equal budget)))",
        manifest_sha256=file_hash(Path(data_dir)/"processed"/"manifest.csv"),
        validation_input_sha256=input_hashes(data_dir,validation),
        core_sha256=core_hashes(project_root),environment=environment())


def stage_a_configs(plan):
    return [dict(method="NSGA-II",population_size=p,mutation_rate=m,pool_multiplier=3)
            for p,m in product(plan["population_grid"],plan["mutation_grid"])]


def stage_b_configs(plan, selected):
    return [dict(method=method,population_size=selected["population_size"],
                 mutation_rate=selected["mutation_rate"],pool_multiplier=pool)
            for pool,method in product(plan["pool_grid"],SCREENERS)]


def make_tasks(plan,configs,stage):
    for config in configs:
        for ident,seed in product(plan["validation_instances"],plan["validation_seeds"]):
            yield dict(stage=stage,instance=ident,seed=seed,**config,
                budget=plan["evaluation_budget"],trees=plan["trees"],
                max_depth=plan["max_depth"],swap_probability=plan["swap_probability"])


def verify_result(saved,task,plan):
    if saved["task"]!=task or saved["plan_hash"]!=object_hash(plan):
        raise ValueError("Checkpoint task or plan identity mismatch")
    row=saved["summary"]
    if (row["method"]!=task["method"] or row["exact_evaluations"]!=task["budget"]
            or row["eligible_evaluations"]!=task["budget"]
            or row["scenario_decodes"]!=30*task["budget"]
            or row["stop_reason"]!="evaluation_budget"
            or not isfinite(row["hypervolume"]) or not isfinite(row["runtime_seconds"])
            or row["runtime_seconds"]<=0 or not saved["pareto"]):
        raise ValueError("Invalid or incomplete validation result")
    if task["method"]=="RF Screening" and row["rf_prediction_count"]<1:
        raise ValueError("RF validation run produced no evaluated predictions")
    return {**task,**row}


def run_stage(plan,configs,stage,data_dir,out,cache):
    tasks=list(make_tasks(plan,configs,stage))
    rows=[]
    for i,task in enumerate(tasks,1):
        ident=task["instance"]
        # Enforce allowed IDs before opening data.
        if ident not in plan["validation_instances"]:
            raise ValueError("Refusing to access non-validation instance")
        path=out/"runs"/stage/(object_hash(task)+".json")
        if path.exists():
            rows.append(verify_result(read_json(path),task,plan))
            continue
        if ident not in cache:
            b=load_benchmark(ident,data_dir)
            if b.split!="validation" or b.partition!="search" or len(b.nominal.jobs)!=10:
                raise ValueError("Validation runner refuses other splits/partitions")
            cache[ident]=b
        b=cache[ident]
        print(f"{stage} {i}/{len(tasks)} | {task['method']} | {ident} | seed={task['seed']} "
              f"| pop={task['population_size']} mut={task['mutation_rate']} pool={task['pool_multiplier']}",flush=True)
        run,aux=run_method(b,task["method"],task["population_size"],task["budget"],task["seed"],
            task["mutation_rate"],task["swap_probability"],task["pool_multiplier"],
            task["trees"],task["max_depth"])
        summary=summarize(b,task["method"],run,aux)
        summary.update(rf_model_fits=sum(u["status"]=="ok" for u in aux.model_updates) if aux else 0,
                       rf_fallback_generations=sum(str(h.get("mode","")).startswith("fallback") for h in run.history),
                       random_screened_evaluations=sum(h.get("random_selected",0) for h in run.history))
        saved=dict(task=task,plan_hash=object_hash(plan),summary=summary,
                   pareto=[policy_row(p,b.nominal) for p in run.comparison_pareto])
        if task["method"]=="Random Screening" and summary["random_screened_evaluations"]<1:
            raise ValueError("Random screening was never activated")
        rows.append(verify_result(saved,task,plan))
        atomic_json(path,saved)
    return rows


def rank_a(rows,plan):
    grouped=defaultdict(list)
    for r in rows:
        if r["method"]!="NSGA-II":
            raise ValueError("Stage A accepts plain NSGA-II only")
        grouped[r["population_size"],r["mutation_rate"]].append(r)
    expected=set(product(plan["population_grid"],plan["mutation_grid"]))
    if set(grouped)!=expected:
        raise ValueError("Incomplete Stage A configuration grid")
    pairs=set(product(plan["validation_instances"],plan["validation_seeds"]))
    table=[]
    for (p,m),rr in grouped.items():
        if len(rr)!=len(pairs) or {(r["instance"],r["seed"]) for r in rr}!=pairs:
            raise ValueError("Incomplete or duplicated Stage A pairs")
        table.append(dict(population_size=p,mutation_rate=m,runs=len(rr),
            mean_hypervolume=mean(r["hypervolume"] for r in rr),std_hypervolume=pstdev(r["hypervolume"] for r in rr),
            median_runtime_seconds=median(r["runtime_seconds"] for r in rr)))
    return sorted(table,key=lambda r:(-r["mean_hypervolume"],r["population_size"],r["mutation_rate"]))


def rank_b(rows,plan):
    grouped=defaultdict(list)
    for r in rows:
        grouped[r["pool_multiplier"]].append(r)
    if set(grouped)!=set(plan["pool_grid"]):
        raise ValueError("Incomplete Stage B pool grid")
    pairs=set(product(plan["validation_instances"],plan["validation_seeds"],SCREENERS))
    table=[]
    for pool,rr in grouped.items():
        if len(rr)!=len(pairs) or {(r["instance"],r["seed"],r["method"]) for r in rr}!=pairs:
            raise ValueError("Incomplete or duplicated Stage B pairs")
        a=[r for r in rr if r["method"]=="Random Screening"]
        b=[r for r in rr if r["method"]=="RF Screening"]
        mh_a=mean(r["hypervolume"] for r in a); mh_b=mean(r["hypervolume"] for r in b)
        table.append(dict(pool_multiplier=pool,runs=len(rr),mean_hypervolume=(mh_a+mh_b)/2,
            random_mean_hypervolume=mh_a,rf_mean_hypervolume=mh_b,
            random_median_runtime_seconds=median(r["runtime_seconds"] for r in a),
            rf_median_runtime_seconds=median(r["runtime_seconds"] for r in b)))
    return sorted(table,key=lambda r:(-r["mean_hypervolume"],r["pool_multiplier"]))


def freeze(plan,a,b,out):
    if plan["smoke"]:
        raise ValueError("Smoke runs may never freeze final settings")
    if (len(plan["validation_instances"])!=7 or len(plan["validation_seeds"])!=2
            or plan["evaluation_budget"]!=BUDGET):
        raise ValueError("Incomplete validation plan")
    return dict(schema_version=2,status="frozen",selection_scope="validation_search_only",
        validation_plan_sha256=file_hash(out/"plan.json"),
        validation_results_sha256=file_hash(out/"validation_runs.csv"),
        validation_instances=plan["validation_instances"],evaluation_instances=plan["evaluation_instances"],
        validation_seeds=plan["validation_seeds"],final_seeds=plan["final_seeds"],
        num_jobs=10,num_machines=3,search_scenarios=30,unseen_scenarios=90,
        evaluation_budget=plan["evaluation_budget"],population_size=a["population_size"],
        mutation_rate=a["mutation_rate"],pool_multiplier=b["pool_multiplier"],
        swap_probability=plan["swap_probability"],trees=plan["trees"],max_depth=plan["max_depth"],
        time_limit_seconds=max(1,ceil(a["median_runtime_seconds"])),
        time_limit_rule=plan["time_limit_rule"],
        fixed_method_parameters=plan["fixed_method_parameters"],
        objective_names=plan["objective_names"],hypervolume_reference=plan["hypervolume_reference"],
        manifest_sha256=plan["manifest_sha256"],validation_input_sha256=plan["validation_input_sha256"],
        core_sha256=plan["core_sha256"],environment=plan["environment"],
        selected_stage_a=a,selected_stage_b=b,
        note="Final configuration frozen before evaluating any evaluation-instance outcomes. Do not tune after final testing.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir",type=Path,default=Path("data"))
    p.add_argument("--output-dir",type=Path)
    p.add_argument("--smoke",action="store_true",help="Tiny validation pipeline check; cannot freeze final settings")
    p.add_argument("--plan-only",action="store_true",help="Print plan; run nothing")
    p.add_argument("--resume",action="store_true",help="Resume compatible checkpointed validation runs")
    args=p.parse_args()
    out=args.output_dir or Path("results/v2/validation_smoke" if args.smoke else "results/v2/validation/jobs10_b2000")
    plan=build_plan(args.data_dir,args.smoke)
    if args.plan_only:
        import json
        print(json.dumps(plan,indent=2))
        return
    plan_path=out/"plan.json"
    if out.exists():
        if not args.resume or not plan_path.exists():
            p.error(f"Output directory already exists: {out}. Use --resume for matching plans.")
        if read_json(plan_path)!=plan:
            p.error("Resume refused: code, data, environment or plan changed")
    else:
        if args.resume:
            p.error("Cannot resume a missing validation directory")
        out.mkdir(parents=True)
        atomic_json(plan_path,plan)
    if (out/"frozen_config.json").exists():
        p.error("Validation already frozen; do not rerun or change settings")
    print(f"Validation-only: {plan['planned_stage_a_runs']} Stage A + {plan['planned_stage_b_runs']} Stage B runs",flush=True)
    cache={}
    rows_a=run_stage(plan,stage_a_configs(plan),"stage_a",args.data_dir,out,cache)
    a=rank_a(rows_a,plan)
    write_csv(out/"stage_a_rankings.csv",a)
    print("Stage A choice:",a[0],flush=True)
    rows_b=run_stage(plan,stage_b_configs(plan,a[0]),"stage_b",args.data_dir,out,cache)
    b=rank_b(rows_b,plan)
    write_csv(out/"stage_b_rankings.csv",b)
    write_csv(out/"validation_runs.csv",rows_a+rows_b)
    print("Stage B choice:",b[0],flush=True)
    if args.smoke:
        print("SMOKE PASSED: no configuration frozen.",flush=True)
    else:
        frozen=freeze(plan,a[0],b[0],out)
        atomic_json(out/"frozen_config.json",frozen)
        import json
        print("FROZEN FINAL CONFIGURATION")
        print(json.dumps(frozen,indent=2))
        print("Saved:",out/"frozen_config.json")


if __name__=="__main__":
    main()
