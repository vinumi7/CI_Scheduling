"""Final protocol: verify validation freeze, checkpoint search, never tune on test."""
import csv
from pathlib import Path
from itertools import product
from random import Random
from math import isfinite
import gzip
import json
import os
import tempfile
import shutil

from src.protocol import atomic_json, read_json, file_hash, object_hash, input_hashes
from src.experiments import METHODS
from src.objectives import OBJECTIVE_NAMES
from src.metrics import objective_bounds, normalise, REFERENCE
from src.nsga2 import dominates

REFERENCES=("FIFO","EDD")
OPTIMISERS=tuple(m for m in METHODS if m not in REFERENCES)
REGIMES=("equal_evaluations","equal_runtime")
FINAL_FILES=("src/final_protocol.py","src/final_summary.py","run_final_experiments.py","run_stress_tests.py")
DEFAULT_VALIDATION=Path("results/v2/validation/jobs10_b2000")
DEFAULT_FINAL=Path("results/v2/final/jobs10_b2000")


def verify_validation(data_dir,validation_dir,project_root):
    from run_validation import build_plan,rank_a,rank_b,freeze
    validation_dir=Path(validation_dir)
    plan=read_json(validation_dir/"plan.json")
    frozen=read_json(validation_dir/"frozen_config.json")
    if plan!=build_plan(data_dir,False,project_root):
        raise ValueError("Validation freeze does not match current code, data or software environment")
    with (validation_dir/"validation_runs.csv").open(newline="",encoding="utf-8") as f:
        rows=list(csv.DictReader(f))
    for r in rows:
        for k in ("seed","population_size","pool_multiplier","budget","exact_evaluations","scenario_decodes","eligible_evaluations","trees"):
            r[k]=int(r[k])
        for k in ("mutation_rate","hypervolume","runtime_seconds"):
            r[k]=float(r[k])
        if (r["exact_evaluations"]!=plan["evaluation_budget"] or
            r["eligible_evaluations"]!=r["exact_evaluations"] or
            r["scenario_decodes"]!=30*r["exact_evaluations"] or r["stop_reason"]!="evaluation_budget"
            or r["budget"]!=plan["evaluation_budget"] or r["trees"]!=plan["trees"]
            or r["stage"] not in ("stage_a","stage_b") or not isfinite(r["hypervolume"])):
            raise ValueError("Incomplete validation rows")
    a=rank_a([r for r in rows if r["stage"]=="stage_a"],plan)[0]
    b_rows=[r for r in rows if r["stage"]=="stage_b"]
    if any(r["population_size"]!=a["population_size"] or r["mutation_rate"]!=a["mutation_rate"] for r in b_rows):
        raise ValueError("Stage B did not use Stage A choice")
    b=rank_b(b_rows,plan)[0]
    if frozen!=freeze(plan,a,b,validation_dir):
        raise ValueError("Frozen configuration or validation evidence changed")
    return frozen


def tasks(config):
    ids=config["evaluation_instances"]
    seeds=config["final_seeds"]
    for ident,method in product(ids,REFERENCES):
        yield dict(instance=ident,seed=None,regime="reference",method=method)
    for regime,ident,seed in product(REGIMES,ids,seeds):
        methods=list(OPTIMISERS)
        # Predeclared reproducible order rotation avoids a fixed method-order effect.
        Random(int(object_hash([regime,ident,seed])[:16],16)).shuffle(methods)
        for method in methods:
            yield dict(instance=ident,seed=seed,regime=regime,method=method)


def task_id(task):
    return object_hash(task)[:24]


def build_plan(data_dir, validation_dir,project_root):
    config=verify_validation(data_dir,validation_dir,project_root)
    return dict(schema_version=2,config=config,
        frozen_config_file_sha256=file_hash(Path(validation_dir)/"frozen_config.json"),
        final_runner_sha256={p:file_hash(Path(project_root)/p) for p in FINAL_FILES},
        evaluation_search_input_sha256=input_hashes(data_dir,config["evaluation_instances"]),
        task_count=len(list(tasks(config))),
        compromise_rule="minimise squared Euclidean distance to zero using input-only search bounds; tie earliest evaluation",
        note="Search phase reads no unseen scenario file. Run every task before freezing front policies.")


def ensure_plan(out,plan,resume):
    out=Path(out)
    path=out/"final_plan.json"
    if out.exists():
        if not resume or not path.exists():
            raise ValueError("Final output exists; use --resume with the same plan")
        if read_json(path)!=plan:
            raise ValueError("Resume refused: frozen plan, code or data changed")
    elif resume:
        raise ValueError("Cannot resume missing output directory")
    else:
        out.mkdir(parents=True)
        atomic_json(path,plan)


def checkpoint_name(task):
    return Path("search_runs")/task_id(task)


def write_gzip_csv(path,rows):
    rows=list(rows)
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with gzip.open(path,"wt",newline="",encoding="utf-8") as f:
        if fields:
            w=csv.DictWriter(f,fieldnames=fields)
            w.writeheader();w.writerows(rows)


def compromise(front,bounds):
    if not front:
        raise ValueError("No policy completed before cutoff")
    return min(front,key=lambda p:(sum(x*x for x in normalise(p.objectives,bounds)),p.evaluation))


def execute_search(task,config,benchmark):
    from src.experiments import run_method,summarize
    if benchmark.split!="evaluation" or benchmark.partition!="search" or benchmark.instance_id!=task["instance"]:
        raise ValueError("Final search requires designated evaluation-instance search scenarios")
    regime=task["regime"]; method=task["method"]
    budget=config["evaluation_budget"] if regime!="equal_runtime" else None
    limit=config["time_limit_seconds"] if regime=="equal_runtime" else None
    seed=task["seed"] if task["seed"] is not None else 0
    run,aux=run_method(benchmark,method,config["population_size"],budget,seed,
            config["mutation_rate"],config["swap_probability"],config["pool_multiplier"],
            config["trees"],config["max_depth"],limit)
    summary=summarize(benchmark,method,run,aux)
    front=run.comparison_pareto
    selected=compromise(front,objective_bounds(benchmark))
    summary.update({f"compromise_{k}":v for k,v in zip(OBJECTIVE_NAMES,selected.objectives)})
    summary.update(compromise_evaluation=selected.evaluation,
        rf_model_fits=sum(u["status"]=="ok" for u in aux.model_updates) if aux else 0,
        rf_fallback_generations=sum(str(h.get("mode","")).startswith("fallback") for h in run.history),
        random_screened_evaluations=sum(h.get("random_selected",0) for h in run.history))
    return run,aux,summary


def save_search(task,plan,out,benchmark,run,aux,summary):
    from run_development import policy_row
    target=Path(out)/checkpoint_name(task)
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():
        raise ValueError("Refusing to replace completed checkpoint")
    tmp=Path(tempfile.mkdtemp(prefix=".pending_",dir=target.parent))
    try:
        write_gzip_csv(tmp/"evaluated_archive.csv.gz",[policy_row(p,benchmark.nominal) for p in run.archive])
        atomic_json(tmp/"history.json",run.history)
        if aux is not None:
            write_gzip_csv(tmp/"screening_log.csv.gz",[{**r,"order":json.dumps(r["order"]),
                        "machines":json.dumps(r["machines"])} for r in aux.screening_log])
            atomic_json(tmp/"model_updates.json",aux.model_updates)
        saved=dict(task=task,plan_hash=object_hash(plan),summary=summary,
            search_bounds=list(objective_bounds(benchmark)),
            pareto=[policy_row(p,benchmark.nominal) for p in run.comparison_pareto],
            artifact_sha256={p.name:file_hash(p) for p in sorted(tmp.iterdir())})
        atomic_json(tmp/"checkpoint.json",saved)
        verify_checkpoint(tmp,task,plan)
        os.rename(tmp,target)
        return saved
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)


def verify_checkpoint(folder,task,plan):
    folder=Path(folder)
    saved=read_json(folder/"checkpoint.json")
    if saved["task"]!=task or saved["plan_hash"]!=object_hash(plan):
        raise ValueError("Search checkpoint identity mismatch")
    if any(file_hash(folder/k)!=v for k,v in saved["artifact_sha256"].items()):
        raise ValueError("Search checkpoint artifact changed")
    c=plan["config"]; s=saved["summary"]; policies=saved["pareto"]
    n=s["exact_evaluations"]; eligible=s["eligible_evaluations"]
    if (s["method"]!=task["method"] or n<eligible or eligible<1 or
        s["scenario_decodes"]!=30*n or s["eligible_scenario_decodes"]!=30*eligible
        or not isfinite(s["hypervolume"]) or not isfinite(s["runtime_seconds"])
        or not policies or len(policies)!=s["pareto_policies"]):
        raise ValueError("Invalid final checkpoint")
    regime=task["regime"]
    if regime=="reference":
        if n!=1 or eligible!=1 or s["stop_reason"]!="deterministic_reference":
            raise ValueError("Invalid deterministic reference")
    elif regime=="equal_evaluations":
        if n!=c["evaluation_budget"] or n!=eligible or s["stop_reason"]!="evaluation_budget":
            raise ValueError("Wrong final exact evaluation budget")
    elif regime=="equal_runtime":
        if s["time_limit_seconds"]!=c["time_limit_seconds"] or s["stop_reason"]!="time_limit":
            raise ValueError("Wrong time cutoff")
        if any(p["completed_seconds"]>c["time_limit_seconds"] for p in policies):
            raise ValueError("A frozen policy missed the cutoff")
    else:
        raise ValueError("Unrecognised regime")
    ids=[p["evaluation"] for p in policies]
    if len(set(ids))!=len(ids) or any(not 1<=i<=eligible for i in ids) or s["compromise_evaluation"] not in ids:
        raise ValueError("Invalid frozen Pareto policy indices")
    points=[tuple(p[k] for k in OBJECTIVE_NAMES) for p in policies]
    if any(any(dominates(q,p) for q in points) for p in points):
        raise ValueError("Dominated policy in search Pareto front")
    return saved


def freeze_search(out,plan,task_list):
    out=Path(out)
    if (out/"search_frozen.json").exists():
        raise ValueError("Search policies already frozen")
    hashes={}
    for task in task_list:
        path=checkpoint_name(task)/"checkpoint.json"
        verify_checkpoint(out/path.parent,task,plan)
        hashes[str(path)]=file_hash(out/path)
    if len(hashes)!=plan["task_count"]:
        raise ValueError("Incomplete search task set")
    atomic_json(out/"search_frozen.json",dict(schema_version=2,status="search_policies_frozen",
        final_plan_sha256=file_hash(out/"final_plan.json"),checkpoint_sha256=hashes,
        search_results_sha256=file_hash(out/"search_runs.csv")))


def verify_search_freeze(out,plan):
    out=Path(out)
    f=read_json(out/"search_frozen.json")
    if (f["status"]!="search_policies_frozen" or f["final_plan_sha256"]!=file_hash(out/"final_plan.json")
        or f["search_results_sha256"]!=file_hash(out/"search_runs.csv")):
        raise ValueError("Search freeze integrity failure")
    expected={str(checkpoint_name(t)/"checkpoint.json"):t for t in tasks(plan["config"])}
    if set(f["checkpoint_sha256"])!=set(expected) or len(expected)!=plan["task_count"]:
        raise ValueError("Search freeze missing tasks")
    for relative,t in expected.items():
        path=out/relative
        if file_hash(path)!=f["checkpoint_sha256"][relative]:
            raise ValueError("Frozen policy checkpoint changed")
        verify_checkpoint(path.parent,t,plan)
    return f
