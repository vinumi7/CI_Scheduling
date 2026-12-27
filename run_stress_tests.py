"""Unseen final testing of already frozen search-policy sets; no optimisation."""
import argparse
import json
from pathlib import Path
from time import perf_counter
from run_development import write_csv
from src.benchmark import load_unseen_benchmark
from src.fitness import evaluate_frozen_policy
from src.metrics import objective_bounds, normalise, hypervolume, insert_nondominated
from src.objectives import OBJECTIVE_NAMES
from src.protocol import atomic_json,read_json,file_hash,object_hash,input_hashes
from src.final_protocol import (DEFAULT_FINAL,DEFAULT_VALIDATION,build_plan,tasks,checkpoint_name,
                               verify_search_freeze,verify_checkpoint,task_id)
from src.final_summary import aggregate,paired

ROOT=Path(__file__).resolve().parent


def verify_independence(data_dir,ident):
    a=read_json(Path(data_dir)/"scenarios"/"search"/f"{ident}.json")["scenarios"]
    b=read_json(Path(data_dir)/"scenarios"/"stress"/f"{ident}.json")["scenarios"]
    def seeds(rr):
        return {r[k] for r in rr for k in ("seed","processing_seed")}
    def joints(rr):
        return {object_hash([r["machines"],r["processing_time_factors"]]) for r in rr}
    if seeds(a)&seeds(b) or joints(a)&joints(b):
        raise ValueError("Search and unseen partitions overlap")


def evaluate_set(benchmark,saved):
    if benchmark.partition!="stress" or benchmark.split!="evaluation":
        raise ValueError("Only frozen policies may be tested on the unseen evaluation partition")
    task=saved["task"]
    if benchmark.instance_id!=task["instance"]:
        raise ValueError("Frozen policy instance mismatch")
    t=perf_counter(); results=[]; front=[]
    bounds=objective_bounds(benchmark)
    for p in saved["pareto"]:
        order=json.loads(p["order"]); assignment=json.loads(p["assignment"])
        result=evaluate_frozen_policy(benchmark,order,assignment)
        point=result.objectives
        front=insert_nondominated(front,normalise(point,bounds))
        results.append(dict(evaluation=p["evaluation"],order=p["order"],assignment=p["assignment"],
            **{f"search_{k}":p[k] for k in OBJECTIVE_NAMES},
            **dict(zip(OBJECTIVE_NAMES,point)),tail_scenarios=list(result.tail_scenario_ids)))
    selected=next(r for r in results if r["evaluation"]==saved["summary"]["compromise_evaluation"])
    search=saved["summary"]
    # Search runtime and RF error metrics retained: unseen time reported separately.
    row={**search,"search_hypervolume":search["hypervolume"],"hypervolume":hypervolume(front),
         "search_pareto_policies":len(results),"unique_pareto_objectives":len(front),
         "pareto_policies":sum(normalise(tuple(r[k] for k in OBJECTIVE_NAMES),bounds) in front for r in results),
         "unseen_policy_evaluations":len(results),"unseen_scenario_decodes":90*len(results),
         "unseen_evaluation_seconds":perf_counter()-t,
         **{f"search_best_{k}":search[f"best_{k}"] for k in OBJECTIVE_NAMES},
         **{f"search_compromise_{k}":search[f"compromise_{k}"] for k in OBJECTIVE_NAMES},
         **{f"best_{k}":min(r[k] for r in results) for k in OBJECTIVE_NAMES},
         **{f"compromise_{k}":selected[k] for k in OBJECTIVE_NAMES}}
    return row,results,list(bounds)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir",type=Path,default=Path("data"))
    p.add_argument("--validation-dir",type=Path,default=DEFAULT_VALIDATION)
    p.add_argument("--output-dir",type=Path,default=DEFAULT_FINAL)
    p.add_argument("--resume",action="store_true")
    a=p.parse_args(); out=a.output_dir
    plan=build_plan(a.data_dir,a.validation_dir,ROOT)
    if read_json(out/"final_plan.json")!=plan:
        raise ValueError("Final search plan changed")
    freeze=verify_search_freeze(out,plan)
    if (out/"final_summary.json").exists():
        p.error("Final evaluation is already complete; do not rerun or tune")
    c=plan["config"]
    # Access actual unseen files only after every search policy is frozen and verified.
    unseen_plan=dict(schema_version=2,search_frozen_sha256=file_hash(out/"search_frozen.json"),
                     unseen_input_sha256=input_hashes(a.data_dir,c["evaluation_instances"],"stress"))
    path=out/"unseen_plan.json"
    if path.exists():
        if not a.resume or read_json(path)!=unseen_plan:
            p.error("Unseen evaluation plan exists or changed; use --resume only for original plan")
    elif a.resume:
        p.error("No unseen checkpoint to resume")
    else:
        atomic_json(path,unseen_plan)
    cache={}; rows=[]; search_rows=[]
    for i,task in enumerate(tasks(c),1):
        src=out/checkpoint_name(task)
        saved=verify_checkpoint(src,task,plan)
        search_rows.append({**task,**saved["summary"]})
        path=out/"unseen_runs"/(task_id(task)+".json")
        key=object_hash(unseen_plan)
        if path.exists():
            record=read_json(path)
            if record["task"]!=task or record["plan_hash"]!=key or record["search_checkpoint_sha256"]!=file_hash(src/"checkpoint.json"):
                raise ValueError("Incompatible unseen checkpoint")
            if (record["summary"]["unseen_policy_evaluations"]!=len(saved["pareto"])
                or record["summary"]["unseen_scenario_decodes"]!=90*len(saved["pareto"])
                or len(record["policies"])!=len(saved["pareto"])):
                raise ValueError("Incomplete unseen checkpoint")
        else:
            ident=task["instance"]
            if ident not in cache:
                verify_independence(a.data_dir,ident)
                cache[ident]=load_unseen_benchmark(ident,a.data_dir)
            print(f"Unseen {i}/{plan['task_count']} | {task['regime']} | {task['method']} | {ident}",flush=True)
            row,policies,bounds=evaluate_set(cache[ident],saved)
            record=dict(task=task,plan_hash=key,search_checkpoint_sha256=file_hash(src/"checkpoint.json"),
                        summary=row,policies=policies,unseen_bounds=bounds)
            atomic_json(path,record)
        rows.append({**task,**record["summary"]})
    write_csv(out/"unseen_runs.csv",rows)
    search_summary=aggregate(search_rows,c,"search"); unseen_summary=aggregate(rows,c,"unseen")
    search_pairs=paired(search_rows,c,"search"); unseen_pairs=paired(rows,c,"unseen")
    write_csv(out/"unseen_summary.csv",unseen_summary)
    write_csv(out/"unseen_paired_comparisons.csv",unseen_pairs)
    write_csv(out/"final_comparison.csv",search_summary+unseen_summary)
    write_csv(out/"final_paired_comparisons.csv",search_pairs+unseen_pairs)
    atomic_json(out/"final_summary.json",dict(schema_version=2,settings=c,task_count=len(rows),
        deterministic_reference_runs=sum(r["regime"]=="reference" for r in rows),
        equal_evaluation_runs=sum(r["regime"]=="equal_evaluations" for r in rows),
        equal_runtime_runs=sum(r["regime"]=="equal_runtime" for r in rows),
        actual_search_evaluations=sum(r["exact_evaluations"] for r in search_rows),
        actual_search_scenario_decodes=sum(r["scenario_decodes"] for r in search_rows),
        unseen_policy_evaluations=sum(r["unseen_policy_evaluations"] for r in rows),
        unseen_scenario_decodes=sum(r["unseen_scenario_decodes"] for r in rows),
        search_summary=search_summary,unseen_summary=unseen_summary,
        paired_comparisons=search_pairs+unseen_pairs,
        notes=["Deterministic references computed once per instance and reused for both comparisons.",
               "All frozen search Pareto policies reevaluated on 90 unseen scenarios; no selection or retuning using unseen outcomes.",
               "Objective minima are componentwise descriptive; the compromise policy was selected on search only.",
               "Hypervolume uses separate input-only bounds for each scenario set, common across methods within that set; do not compare raw search HV against unseen HV directly.",
               "RF prediction errors are pre-evaluation predictions of selected search candidates, not errors on all unseen candidates.",
               "Intervals are descriptive paired bootstrap intervals over seven instance clusters, not 70 independent instances."]))
    print("FINAL TESTING COMPLETE — results/v2/final contains actual measured results.",flush=True)


if __name__=="__main__":
    main()
