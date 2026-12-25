"""Independent stress assessment of frozen, exactly evaluated search policies.

No optimisation, model fitting, tuning or replacement policy selection.
All archive policies are replayed on 30 modified calendars; the preselected
compromise policy is also measured on nominal and per-severity calendars.
"""
import argparse
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.benchmark import Benchmark, load_benchmark, read_calendar
from src.data import Instance
from src.scheduler import decode
from src.objectives import evaluate
from src.fitness import validate_schedule
from src.metrics import objective_bounds, normalise, insert_nondominated, hypervolume, REFERENCE
from run_nsga2 import write_csv
from run_validation import hash_file, atomic_json
from run_final_experiments import rows_csv, describe, bootstrap_instance_means, NAMES


def load_stress(ident,data_dir):
    search=load_benchmark(ident,data_dir)
    source=data_dir/"processed"/"instances"/f"{ident}.json"
    raw=json.loads((data_dir/"scenarios"/"stress"/f"{ident}.json").read_text())
    if (raw["instance_id"]!=ident or raw["partition"]!="stress" or
        raw["source_split"]!=search.split or raw["source_sha256"]!=hash_file(source)
        or raw["num_jobs"]!=len(search.scenarios[0][1].jobs)):
        raise ValueError("Stress provenance mismatch")
    expected=["nominal"]+[f"stress_{level}_{draw:02d}"
                          for level in ("low","moderate","high") for draw in range(1,11)]
    records=raw["scenarios"]
    if raw["scenario_count"]!=31 or [r["scenario_id"] for r in records]!=expected:
        raise ValueError("Expected nominal plus thirty stress draws")
    search_raw=json.loads((data_dir/"scenarios"/"search"/f"{ident}.json").read_text())
    search_seeds={r["seed"] for r in search_raw["scenarios"][1:]}
    seeds={r["seed"] for r in records[1:]}
    if records[0]["seed"] is not None or None in seeds or len(seeds)!=30 or seeds&search_seeds:
        raise ValueError("Stress draws do not have independent seeds")
    nominal=search.scenarios[0][1]
    scenarios=[]
    for r in records:
        calendar=read_calendar(r["machines"])
        if r["scenario_id"]=="nominal" and calendar!=nominal.downtime:
            raise ValueError("Nominal stress calendar differs from search")
        for m,intervals in nominal.downtime.items():
            for a,b in intervals:
                if not any(x<=a and y>=b for x,y in calendar[m]):
                    raise ValueError("Stress calendar removed nominal downtime")
        scenarios.append((r["scenario_id"],Instance(nominal.jobs,calendar)))
    return Benchmark(ident,search.split,tuple(scenarios))


def evaluate_on(instance,order,assignment):
    schedule=decode(instance,order,assignment)
    validate_schedule(instance,schedule,order,assignment)
    return evaluate(schedule)


def stress_run(benchmark,source_folder,out,budget):
    out.mkdir(parents=True,exist_ok=True)
    complete=out/"summary.json"
    if complete.exists():
        row=json.loads(complete.read_text())
        if row["instance"]!=benchmark.instance_id or row["policies_replayed"]!=budget:
            raise ValueError("Cached stress result does not match inputs")
        for name in ("stress_archive.csv","stress_pareto_front.csv","compromise_scenarios.csv"):
            if not (out/name).is_file():
                raise ValueError("Missing completed stress output")
        print("      already complete",flush=True)
        return row
    source_summary=json.loads((source_folder/"summary.json").read_text())
    archive=rows_csv(source_folder/"evaluated_archive.csv")
    compromise=json.loads((source_folder/"compromise_policy.json").read_text())
    if (len(archive)!=budget or source_summary["exact_evaluations"]!=budget
            or [int(r["evaluation"]) for r in archive]!=list(range(1,budget+1))
            or source_summary["instance"]!=benchmark.instance_id):
        raise ValueError("Incomplete or mismatched search archive")
    fixed=[r for r in archive if int(r["evaluation"])==compromise["evaluation"]]
    if len(fixed)!=1 or json.loads(fixed[0]["order"])!=json.loads(compromise["order"]) or json.loads(fixed[0]["assignment"])!=json.loads(compromise["assignment"]):
        raise ValueError("Frozen compromise not found in exact archive")
    bounds=objective_bounds(benchmark)
    nominal=benchmark.scenarios[0][1]
    modified=benchmark.scenarios[1:]
    if len(modified)!=30:
        raise ValueError("Expected 30 modified calendars")
    start=perf_counter()
    rows=[]; front=[]; compromise_records=None
    for p in archive:
        order=json.loads(p["order"]); assignment=json.loads(p["assignment"])
        evaluated=[evaluate_on(s,order,assignment) for _,s in modified]
        cols=list(zip(*evaluated))
        scores=tuple(mean(c) for c in cols)
        point=normalise(scores,bounds)
        front=insert_nondominated(front,point)
        row=dict(evaluation=int(p["evaluation"]),order=p["order"],assignment=p["assignment"],
                 **{f"search_{k}":float(p[k]) for k in NAMES},
                 **{f"stress_mean_{k}":s for k,s in zip(NAMES,scores)})
        rows.append(row)
        if int(p["evaluation"])==compromise["evaluation"]:
            nominal_scores=evaluate_on(nominal,order,assignment)
            compromise_records=[dict(scenario="nominal",severity="nominal",**dict(zip(NAMES,nominal_scores)))]
            for (name,_),s in zip(modified,evaluated):
                compromise_records.append(dict(scenario=name,severity=name.split("_")[1],**dict(zip(NAMES,s))))
    if compromise_records is None:
        raise ValueError("Compromise replay missing")
    front_set=set(front)
    front_rows=[r for r in rows if normalise(tuple(r[f"stress_mean_{k}"] for k in NAMES),bounds) in front_set]
    write_csv(out/"stress_archive.csv",rows)
    write_csv(out/"stress_pareto_front.csv",front_rows)
    write_csv(out/"compromise_scenarios.csv",compromise_records)
    modified_scores=compromise_records[1:]
    summary=dict(instance=benchmark.instance_id,method=source_summary["method"],seed=source_summary["seed"],
        policies_replayed=budget,modified_scenarios=30,modified_scenario_decodes=budget*30,
        nominal_compromise_decodes=1,stress_hypervolume=hypervolume(front),
        stress_nondominated_objective_vectors=len(front_set),stress_nondominated_policies=len(front_rows),
        stress_objective_bounds=dict(zip(NAMES,bounds)),normalised_reference=list(REFERENCE),
        compromise_evaluation=compromise["evaluation"],stress_runtime_seconds=perf_counter()-start,
        **{f"compromise_nominal_{k}":compromise_records[0][k] for k in NAMES},
        **{f"compromise_mean_{k}":mean(r[k] for r in modified_scores) for k in NAMES},
        **{f"compromise_worst_{k}":max(r[k] for r in modified_scores) for k in NAMES})
    atomic_json(complete,summary)
    print(f"      stress HV={summary['stress_hypervolume']:.6f}; {summary['stress_runtime_seconds']:.2f}s",flush=True)
    return summary


def aggregate(out,rows,ids,seeds):
    write_csv(out/"stress_runs.csv",rows)
    pairs=[]; instance_means=[]
    for ident in ids:
        diffs=[]
        for seed in seeds:
            a,b=(next(r for r in rows if r["instance"]==ident and r["seed"]==seed and r["method"]==m)
                 for m in ("nsga2","hybrid"))
            diff=b["stress_hypervolume"]-a["stress_hypervolume"]
            diffs.append(diff)
            pairs.append(dict(instance=ident,seed=seed,
                nsga2_stress_hypervolume=a["stress_hypervolume"],
                hybrid_stress_hypervolume=b["stress_hypervolume"],
                hybrid_minus_nsga2=diff))
        instance_means.append(dict(instance=ident,mean_hybrid_minus_nsga2=mean(diffs)))
    write_csv(out/"stress_paired_runs.csv",pairs)
    write_csv(out/"stress_instance_means.csv",instance_means)
    by_method={}
    for m in ("nsga2","hybrid"):
        rr=[r for r in rows if r["method"]==m]
        by_method[m]={k:describe(r[k] for r in rr) for k in (
            "stress_hypervolume", "stress_runtime_seconds",
            *(f"compromise_{stat}_{k}" for stat in ("nominal","mean","worst") for k in NAMES))}
    d=[r["mean_hybrid_minus_nsga2"] for r in instance_means]
    summary=dict(paired_runs=len(pairs),instances=len(ids),seeds_per_instance=len(seeds),
        total_policies_replayed=sum(r["policies_replayed"] for r in rows),
        total_modified_scenario_decodes=sum(r["modified_scenario_decodes"] for r in rows),
        total_nominal_compromise_decodes=sum(r["nominal_compromise_decodes"] for r in rows),
        descriptions=by_method,instance_level_paired_stress_hv_difference={
            **describe(d),"bootstrap_95_percent_interval":bootstrap_instance_means(d)},
        hybrid_hv_wins=sum(r["hybrid_minus_nsga2"]>0 for r in pairs),
        nsga2_hv_wins=sum(r["hybrid_minus_nsga2"]<0 for r in pairs),
        ties=sum(r["hybrid_minus_nsga2"]==0 for r in pairs),
        note="Stress mean excludes nominal; stress HV uses separate common bounds. Independently generated calendars may coincide by chance. No reoptimisation or retraining.")
    atomic_json(out/"stress_final_summary.json",summary)
    fig,ax=plt.subplots(figsize=(8,5),layout="constrained")
    ax.barh(ids,d,color=["#43836A" if x>=0 else "#C27854" for x in d])
    ax.axvline(0,color="black",lw=.8)
    ax.set(xlabel="Mean hybrid minus standard stress hypervolume",
           title="Independent stress performance by held-out instance")
    fig.savefig(out/"stress_hv_differences.png",dpi=180);plt.close(fig)
    severity=[]
    for m in ("nsga2","hybrid"):
        all_rows=[]
        for ident in ids:
            for seed in seeds:
                rr=rows_csv(out/"runs"/ident/f"seed{seed}"/m/"compromise_scenarios.csv")
                all_rows.extend(rr)
        for level in ("nominal","low","moderate","high"):
            subset=[r for r in all_rows if r["severity"]==level]
            severity.append(dict(method=m,severity=level,**{k:mean(float(r[k]) for r in subset) for k in NAMES}))
    write_csv(out/"compromise_severity_means.csv",severity)
    fig,axes=plt.subplots(1,3,figsize=(13,4.5),layout="constrained")
    for ax,k in zip(axes,NAMES):
        for m,label in (("nsga2","NSGA-II"),("hybrid","RF-assisted")):
            rr=[r for r in severity if r["method"]==m]
            ax.plot([r["severity"] for r in rr],[r[k] for r in rr],marker="o",label=label)
        ax.set_title(k.replace("_"," ").title());ax.grid(alpha=.2)
    axes[0].legend();fig.suptitle("Frozen compromise schedules under disruption severity (lower is better)")
    fig.savefig(out/"compromise_severity.png",dpi=180);plt.close(fig)
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--final-dir",type=Path,default=Path("results/final/jobs10_p100_b2000"))
    p.add_argument("--data-dir",type=Path,default=Path("data"))
    p.add_argument("--output-dir",type=Path,default=Path("results/stress/jobs10_p100_b2000"))
    a=p.parse_args()
    final=json.loads((a.final_dir/"final_summary.json").read_text())
    freeze=json.loads((a.final_dir/"frozen_config.json").read_text())
    ids,seeds=freeze["final_ids"],freeze["final_seeds"]
    budget=freeze["validation"]["budget"]
    if len(ids)!=7 or len(seeds)!=10 or budget!=2000 or final["paired_runs"]!=70 or final["total_algorithm_runs"]!=140:
        raise ValueError("Complete the frozen 140-run evaluation first")
    code_root=Path(__file__).resolve().parent
    for name,value in freeze["code_sha256"].items():
        if hash_file(code_root/name)!=value:
            raise ValueError(f"Frozen search code changed: {name}")
    if hash_file(a.data_dir/"processed"/"manifest.csv")!=freeze["validation"]["manifest_sha256"]:
        raise ValueError("Dataset manifest changed after validation")
    for ident,value in freeze["final_search_sha256"].items():
        if hash_file(a.data_dir/"scenarios"/"search"/f"{ident}.json")!=value:
            raise ValueError("Final search calendar changed")
    # Verify all search archives and frozen policies exist before reading stress outcomes.
    hashes={}
    for ident in ids:
        for seed in seeds:
            for m in ("nsga2","hybrid"):
                rel=Path("runs")/ident/f"seed{seed}"/m
                for name in ("summary.json","evaluated_archive.csv","compromise_policy.json"):
                    hashes[str(rel/name)]=hash_file(a.final_dir/rel/name)
    out=a.output_dir
    out.mkdir(parents=True,exist_ok=True)
    plan=dict(final_summary_sha256=hash_file(a.final_dir/"final_summary.json"),
        frozen_config_sha256=hash_file(a.final_dir/"frozen_config.json"),source_hashes=hashes,
        stress_calendar_hashes={i:hash_file(a.data_dir/"scenarios"/"stress"/f"{i}.json") for i in ids},
        stress_runner_sha256=hash_file(Path(__file__).resolve()),instances=ids,seeds=seeds,budget=budget)
    plan_file=out/"stress_plan.json"
    if plan_file.exists() and json.loads(plan_file.read_text())!=plan:
        raise ValueError("Stress input or code changed; do not mix runs")
    atomic_json(plan_file,plan)
    rows=[]
    for i,ident in enumerate(ids):
        b=load_stress(ident,a.data_dir)
        if b.split!="evaluation":
            raise ValueError("Not a held-out instance")
        for j,seed in enumerate(seeds):
            print(f"[{i*len(seeds)+j+1}/70] {ident} seed {seed}",flush=True)
            for m in ("nsga2","hybrid"):
                rel=Path("runs")/ident/f"seed{seed}"/m
                print(f"    {m} replaying frozen policies",flush=True)
                rows.append(stress_run(b,a.final_dir/rel,out/rel,budget))
            write_csv(out/"completed_stress_runs.csv",rows)
    summary=aggregate(out,rows,ids,seeds)
    print(json.dumps(summary,indent=2))
    print(f"Stress evaluation complete: {out}",flush=True)


if __name__=="__main__":
    main()
