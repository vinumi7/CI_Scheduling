"""Frozen paired final evaluation for the ten-job CI scheduling problem.

Uses search calendars only. Independent stress evaluation is a later stage.
Completed individual runs are saved immediately and can be resumed.
"""
import argparse
import csv
import gzip
import json
import platform
from pathlib import Path
from random import Random
from statistics import mean, median, stdev, quantiles
from time import perf_counter

import numpy
import sklearn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.benchmark import load_benchmark
from src.hybrid import run_hybrid
from src.nsga2 import run_nsga2
from src.metrics import (REFERENCE, objective_bounds, normalise,
                         hypervolume, insert_nondominated)
from run_nsga2 import write_csv
from run_validation import hash_file, atomic_json, save_archive

NAMES=("makespan","weighted_tardiness","direct_waiting")


def rows_csv(path):
    with path.open(newline="",encoding="utf-8") as f:
        return list(csv.DictReader(f))


def checkpoints(archive,bounds,target,interval=100):
    front=[]
    previous_hv=0.0
    reached=None
    history=[]
    for i,p in enumerate(archive,1):
        next_front=insert_nondominated(front,normalise(p.objectives,bounds))
        changed=next_front is not front
        front=next_front
        # Evaluate HV on changes only until the first target attainment.
        if reached is None and changed:
            previous_hv=hypervolume(front)
            if previous_hv>=target:
                reached=i
        if i%interval==0 or i==len(archive):
            previous_hv=hypervolume(front)
            history.append(dict(exact_evaluations=i,hypervolume=previous_hv))
    return history,reached,previous_hv


def policy_row(ind,instance):
    return dict(evaluation=ind.evaluation,generation=ind.generation,
                order=json.dumps(ind.chromosome.order),
                assignment=json.dumps(ind.chromosome.assignment(instance),sort_keys=True),
                **dict(zip(NAMES,ind.objectives)))


def compressed_csv(path,rows):
    if not rows:
        return
    with gzip.open(path,"wt",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)


def perform_method(benchmark,method,seed,population,budget,depth,target,folder,trees=200):
    """Evaluate, persist the exact archive, and select compromise on search only."""
    folder.mkdir(parents=True,exist_ok=True)
    complete=folder/"summary.json"
    if complete.exists():
        row=json.loads(complete.read_text())
        expected=(benchmark.instance_id,method,seed,population,budget,depth if method=="hybrid" else None)
        actual=(row["instance"],row["method"],row["seed"],row["population"],row["budget"],row["max_depth"])
        if actual!=expected or row["exact_evaluations"]!=budget:
            raise ValueError(f"Existing run mismatch: {folder}")
        for name in ("evaluated_archive.csv","pareto_front.csv","history.csv","convergence.csv","compromise_policy.json"):
            if not (folder/name).is_file():
                raise ValueError(f"Missing saved output: {folder/name}")
        print(f"    {method}: already complete",flush=True)
        return row
    print(f"    {method}: running",flush=True)
    instance=benchmark.scenarios[0][1]
    h=None
    if method=="nsga2":
        result=run_nsga2(benchmark,population,budget,seed)
    elif method=="hybrid":
        h=run_hybrid(benchmark,population,budget,seed,trees=trees,max_depth=depth)
        result=h.run
    else:
        raise ValueError("Unknown method")
    if len(result.archive)!=budget or result.history[-1]["scenario_decodes"]!=7*budget:
        raise ValueError("Incorrect exact evaluation budget")
    bounds=objective_bounds(benchmark)
    convergence,reached,hv=checkpoints(result.archive,bounds,target)
    front_hv=hypervolume([normalise(p.objectives,bounds) for p in result.pareto])
    if abs(hv-front_hv)>1e-10:
        raise ValueError("Archive HV does not match saved Pareto front")
    # Select before stress calendars are opened; deterministic tie-breaking.
    compromise=min(result.pareto,key=lambda p:(sum(normalise(p.objectives,bounds)),
                                                 p.chromosome.signature(instance),p.evaluation))
    save_archive(folder,result,instance)
    write_csv(folder/"pareto_front.csv",[policy_row(p,instance) for p in result.pareto])
    write_csv(folder/"convergence.csv",convergence)
    atomic_json(folder/"compromise_policy.json",{
        **policy_row(compromise,instance),
        "selection_rule":"Minimum sum of normalised search objectives; tie by machine queues, then evaluation",
        "normalised_objectives":normalise(compromise.objectives,bounds)})
    if h is not None:
        atomic_json(folder/"model_updates.json",h.model_updates)
        compressed_csv(folder/"screening_log.csv.gz",[
            {**r,"order":json.dumps(r["order"]),"machines":json.dumps(r["machines"])}
            for r in h.screening_log])
        compressed_csv(folder/"training_archive.csv.gz",[
            {**policy_row(p,instance),**dict(zip(h.feature_names,f))}
            for p,f in zip(result.archive,h.features)])
    row=dict(instance=benchmark.instance_id,split=benchmark.split,method=method,seed=seed,
             population=population,budget=budget,max_depth=depth if method=="hybrid" else None,
             exact_evaluations=len(result.archive),scenario_decodes=7*len(result.archive),
             hypervolume=hv,hypervolume_target=target,target_evaluations=reached,
             target_reached=reached is not None,runtime_seconds=result.seconds,
             objective_bounds=dict(zip(NAMES,bounds)),normalised_reference=list(REFERENCE),
             pareto_policies=len(result.pareto),
             unique_pareto_objective_vectors=len({p.objectives for p in result.pareto}),
             attempted_proposals=result.stats.attempted,duplicate_proposals=result.stats.duplicates,
             fallback_generations=sum(x.get("mode","").startswith("fallback") for x in result.history),
             warmup_evaluations=sum(p.generation<=5 for p in result.archive),
             **{f"best_{k}":min(p.objectives[i] for p in result.pareto) for i,k in enumerate(NAMES)})
    atomic_json(complete,row)
    print(f"      HV={hv:.6f}; runtime={result.seconds:.2f}s; target calls={reached}",flush=True)
    return row


def verify_pair(folder,a,b):
    fields=("instance","seed","budget","population","exact_evaluations","scenario_decodes")
    if any(a[k]!=b[k] for k in fields):
        raise ValueError("Unmatched experimental pair")
    count=b["warmup_evaluations"]
    ar=rows_csv(folder/"nsga2"/"evaluated_archive.csv")
    br=rows_csv(folder/"hybrid"/"evaluated_archive.csv")
    if len(ar)!=a["budget"] or len(br)!=b["budget"] or ar[:count]!=br[:count]:
        raise ValueError("Paired warm-up or archive length mismatch")
    return dict(instance=a["instance"],seed=a["seed"],identical_warmup=count,
                nsga2_hypervolume=a["hypervolume"],hybrid_hypervolume=b["hypervolume"],
                hybrid_minus_nsga2_hypervolume=b["hypervolume"]-a["hypervolume"],
                nsga2_seconds=a["runtime_seconds"],hybrid_seconds=b["runtime_seconds"],
                nsga2_target_evaluations=a["target_evaluations"],
                hybrid_target_evaluations=b["target_evaluations"])


def describe(values):
    values=list(values)
    q1,_,q3=quantiles(values,n=4,method="inclusive") if len(values)>1 else [values[0]]*3
    return dict(n=len(values),mean=mean(values),std=stdev(values) if len(values)>1 else 0.0,
                median=median(values),q1=q1,q3=q3)


def bootstrap_instance_means(values,seed=20261225,repeats=10000):
    rng=Random(seed)
    values=list(values)
    draws=sorted(mean(rng.choices(values,k=len(values))) for _ in range(repeats))
    return [draws[int(.025*(repeats-1))],draws[int(.975*(repeats-1))]]


def aggregate(out,rows,pairs,ids,seeds):
    write_csv(out/"final_runs.csv",rows)
    write_csv(out/"paired_runs.csv",pairs)
    instance_rows=[]
    for ident in ids:
        pp=[p for p in pairs if p["instance"]==ident]
        if len(pp)!=len(seeds):
            raise ValueError("Incomplete paired instance")
        instance_rows.append(dict(instance=ident,paired_seeds=len(pp),
            nsga2_mean_hypervolume=mean(p["nsga2_hypervolume"] for p in pp),
            hybrid_mean_hypervolume=mean(p["hybrid_hypervolume"] for p in pp),
            mean_hybrid_minus_nsga2=mean(p["hybrid_minus_nsga2_hypervolume"] for p in pp)))
    write_csv(out/"instance_means.csv",instance_rows)
    summary={}
    for method in ("nsga2","hybrid"):
        rr=[r for r in rows if r["method"]==method]
        attained=[r["target_evaluations"] for r in rr if r["target_reached"]]
        summary[method]={k:describe(r[k] for r in rr) for k in
                         ("hypervolume","runtime_seconds","pareto_policies",*("best_"+k for k in NAMES))}
        summary[method]["target_attainment"]={
            "attained":len(attained),"total":len(rr),"not_attained":len(rr)-len(attained),
            "median_calls_among_attained_only":median(attained) if attained else None}
    diffs=[r["mean_hybrid_minus_nsga2"] for r in instance_rows]
    full=dict(instances=len(ids),paired_seeds=len(seeds),paired_runs=len(pairs),
              total_algorithm_runs=len(rows),budget_per_run=rows[0]["budget"],
              descriptions=summary,instance_level_paired_hypervolume_difference={
                  **describe(diffs),"bootstrap_95_percent_interval":bootstrap_instance_means(diffs),
                  "note":"Resampling the seven instance-level mean differences, not individual seeds."},
              hybrid_hv_wins=sum(p["hybrid_minus_nsga2_hypervolume"]>0 for p in pairs),
              nsga2_hv_wins=sum(p["hybrid_minus_nsga2_hypervolume"]<0 for p in pairs),
              ties=sum(p["hybrid_minus_nsga2_hypervolume"]==0 for p in pairs),
              note="Held-out 10-job evaluation on search calendars. Independent stress testing is separate.")
    atomic_json(out/"final_summary.json",full)
    # Average checkpoint HV on the same 70 instance/seed pairs.
    series={}
    for method in ("nsga2","hybrid"):
        values={}
        for ident in ids:
            for seed in seeds:
                for r in rows_csv(out/"runs"/ident/f"seed{seed}"/method/"convergence.csv"):
                    values.setdefault(int(r["exact_evaluations"]),[]).append(float(r["hypervolume"]))
        series[method]={k:mean(v) for k,v in values.items()}
    x=sorted(series["nsga2"])
    write_csv(out/"mean_convergence.csv",[dict(exact_evaluations=k,
        nsga2_mean_hv=series["nsga2"][k],hybrid_mean_hv=series["hybrid"][k]) for k in x])
    fig,ax=plt.subplots(figsize=(8,5),layout="constrained")
    ax.plot(x,[series["nsga2"][k] for k in x],label="NSGA-II")
    ax.plot(x,[series["hybrid"][k] for k in x],label="RF-assisted NSGA-II")
    ax.axvline(600,ls="--",color="grey",label="End of warm-up")
    ax.set(xlabel="Exact fitness evaluations",ylabel="Mean normalised hypervolume",
           title="Held-out 10-job evaluation: mean convergence")
    ax.legend();ax.grid(alpha=.2);fig.savefig(out/"mean_convergence.png",dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5),layout="constrained")
    ax.barh([r["instance"] for r in instance_rows],diffs,
            color=["#43836A" if d>=0 else "#C27854" for d in diffs])
    ax.axvline(0,color="black",lw=.8)
    ax.set(xlabel="Mean hybrid minus standard hypervolume",title="Paired differences by held-out instance")
    fig.savefig(out/"instance_hv_differences.png",dpi=180);plt.close(fig)
    return full


def freeze(validation,data_dir,out):
    v=json.loads(validation.read_text())
    if v.get("status")!="validation_complete_proposed_final_plan":
        raise ValueError("Complete validation before freezing")
    if v["jobs"]!=10 or v["population"]!=100 or v["budget"]!=2000:
        raise ValueError("This runner is for the frozen 10-job, 100-population, 2,000-budget plan")
    if v["trees_per_objective"]!=200 or v["min_samples_leaf"]!=2 or v["chosen_max_depth"] not in (12,None):
        raise ValueError("Unexpected RF configuration")
    if v["screening_exploit_fraction"]!=.8 or v["initial_warmup_generations"]!=5 or v["retrain_every_screened_generations"]!=5:
        raise ValueError("Unexpected screening configuration")
    manifest=data_dir/"processed"/"manifest.csv"
    if hash_file(manifest)!=v["manifest_sha256"]:
        raise ValueError("Manifest changed after validation")
    records=rows_csv(manifest)
    ids=sorted(r["instance_id"] for r in records if r["num_jobs"]=="10" and r["split"]=="evaluation")
    if ids!=v["evaluation_ids"] or len(ids)!=7:
        raise ValueError("Held-out partition mismatch")
    for ident,expected in v["validation_search_sha256"].items():
        if hash_file(data_dir/"scenarios"/"search"/f"{ident}.json")!=expected:
            raise ValueError("Validation search calendar changed")
    seeds=v["proposed_final_seeds"]
    if seeds!=list(range(201,211)):
        raise ValueError("Expected original ten fixed final seeds")
    code=Path(__file__).resolve().parent
    source_files=[code/"run_final_experiments.py",code/"run_validation.py",code/"run_nsga2.py"]
    source_files+=list((code/"src").glob("*.py"))
    plan=dict(validation_summary_sha256=hash_file(validation),validation=v,
              final_search_sha256={i:hash_file(data_dir/"scenarios"/"search"/f"{i}.json") for i in ids},
              code_sha256={str(p.relative_to(code)):hash_file(p) for p in sorted(source_files)},
              versions=dict(python=platform.python_version(),sklearn=sklearn.__version__,numpy=numpy.__version__),
              final_ids=ids,final_seeds=seeds,status="frozen_before_final_evaluation")
    file=out/"frozen_config.json"
    if file.exists() and json.loads(file.read_text())!=plan:
        raise ValueError("Frozen plan, source files or environment changed; do not silently mix runs")
    atomic_json(file,plan)
    return v,ids,seeds


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--validation",type=Path,default=Path("results/validation/jobs10_p100_b2000_s101/validation_summary.json"))
    p.add_argument("--data-dir",type=Path,default=Path("data"))
    p.add_argument("--output-dir",type=Path,default=Path("results/final/jobs10_p100_b2000"))
    p.add_argument("--prepare-only",action="store_true",help="Freeze configuration and exit before optimisation")
    a=p.parse_args()
    out=a.output_dir
    out.mkdir(parents=True,exist_ok=True)
    v,ids,seeds=freeze(a.validation,a.data_dir,out)
    print(f"Frozen: {len(ids)} held-out instances × {len(seeds)} seeds = {len(ids)*len(seeds)} pairs",flush=True)
    if a.prepare_only:
        return
    rows,pairs=[],[]
    started=perf_counter()
    for k,ident in enumerate(ids):
        b=load_benchmark(ident,a.data_dir)
        if b.split!="evaluation":
            raise ValueError("Not a held-out instance")
        for j,seed in enumerate(seeds):
            print(f"[{k*len(seeds)+j+1}/{len(ids)*len(seeds)}] {ident}, seed {seed}",flush=True)
            folder=out/"runs"/ident/f"seed{seed}"
            args=(seed,v["population"],v["budget"],v["chosen_max_depth"],v["hypervolume_target"])
            # Alternate execution order by seed to reduce systematic runtime bias.
            methods=("nsga2","hybrid") if j%2==0 else ("hybrid","nsga2")
            pair={m:perform_method(b,m,*args,folder/m) for m in methods}
            rows.extend([pair["nsga2"],pair["hybrid"]])
            pairs.append(verify_pair(folder,pair["nsga2"],pair["hybrid"]))
            write_csv(out/"completed_pairs.csv",pairs)
            print(f"    Completed pairs: {len(pairs)}; elapsed this session: {(perf_counter()-started)/60:.1f} min",flush=True)
    summary=aggregate(out,rows,pairs,ids,seeds)
    print(json.dumps(summary,indent=2))
    print(f"Final evaluation complete: {out}",flush=True)


if __name__=="__main__":
    main()
