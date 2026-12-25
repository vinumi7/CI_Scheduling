"""Compare paired development archives without reading independent stress calendars."""
import argparse
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.benchmark import load_benchmark
from src.metrics import (REFERENCE, objective_bounds, normalise, insert_nondominated,
                         hypervolume, dispatch_scores)
from run_nsga2 import write_csv

NAMES=("makespan","weighted_tardiness","direct_waiting")
LABELS=("Makespan","Weighted tardiness","Direct downtime waiting")


def read_run(folder):
    summary=json.loads((folder/"summary.json").read_text())
    with (folder/"evaluated_archive.csv").open(newline="",encoding="utf-8") as f:
        rows=list(csv.DictReader(f))
    if len(rows)!=summary["exact_evaluations"] or len(rows)!=summary["evaluation_budget"]:
        raise ValueError(f"Incomplete exact archive: {folder}")
    if [int(r["evaluation"]) for r in rows]!=list(range(1,len(rows)+1)):
        raise ValueError(f"Missing or unordered evaluation indices: {folder}")
    if summary["scenario_decodes"]!=7*len(rows):
        raise ValueError("Scenario decode count mismatch")
    return summary,rows


def scores(row):
    return tuple(float(row[k]) for k in NAMES)


def convergence(rows,bounds,checkpoints):
    front=[]
    values={}
    for i,row in enumerate(rows,1):
        front=insert_nondominated(front,normalise(scores(row),bounds))
        if i in checkpoints:
            values[i]=hypervolume(front)
    return values,front


def compare(base_dir,hybrid_dir,data_dir,out_dir,interval=100):
    a,ar=read_run(base_dir)
    b,br=read_run(hybrid_dir)
    fields=("instance","split","seed","population_size","evaluation_budget",
            "exact_evaluations","scenario_decodes")
    if any(a[k]!=b[k] for k in fields):
        raise ValueError("Runs are not paired on instance, seed, population and budget")
    if a["split"]!="development" or "standard NSGA-II" not in a["algorithm"] or b["algorithm"]!="RF-assisted NSGA-II":
        raise ValueError("Expected standard and hybrid development runs")
    warmup=b["warmup_evaluations"]
    for x,y in zip(ar[:warmup],br[:warmup]):
        if (json.loads(x["order"])!=json.loads(y["order"]) or
            json.loads(x["assignment"])!=json.loads(y["assignment"]) or
            scores(x)!=scores(y)):
            raise ValueError("Warm-up differs; investigate before comparison")
    benchmark=load_benchmark(a["instance"],data_dir)
    if benchmark.split!=a["split"]:
        raise ValueError("Benchmark split mismatch")
    bounds=objective_bounds(benchmark)
    budget=len(ar)
    checkpoints=set(range(interval,budget+1,interval))|{budget}
    av,af=convergence(ar,bounds,checkpoints)
    bv,bf=convergence(br,bounds,checkpoints)
    dispatch={rule:dispatch_scores(benchmark,rule) for rule in ("FIFO","EDD")}
    dispatch_hv={r:hypervolume([normalise(s,bounds)]) for r,s in dispatch.items()}
    out_dir.mkdir(parents=True,exist_ok=False)
    records=[dict(exact_evaluations=i,nsga2_hypervolume=av[i],hybrid_hypervolume=bv[i])
             for i in sorted(checkpoints)]
    write_csv(out_dir/"convergence.csv",records)
    write_csv(out_dir/"dispatching_baselines.csv",[
        dict(rule=r,**dict(zip(NAMES,s)),hypervolume=dispatch_hv[r]) for r,s in dispatch.items()])
    summary=dict(instance=a["instance"],seed=a["seed"],split=a["split"],
        evaluation_budget=budget,scenario_decodes_per_method=a["scenario_decodes"],
        identical_warmup_evaluations=warmup,objective_bounds=dict(zip(NAMES,bounds)),
        normalised_reference=REFERENCE,
        nsga2_hypervolume=av[budget],hybrid_hypervolume=bv[budget],
        hypervolume_change_percent=(bv[budget]/av[budget]-1)*100 if av[budget]>0 else None,
        nsga2_runtime_seconds=a["runtime_seconds"],hybrid_runtime_seconds=b["runtime_seconds"],
        runtime_ratio=b["runtime_seconds"]/a["runtime_seconds"] if a["runtime_seconds"]>0 else None,
        nsga2_nondominated_objective_vectors=len(af),hybrid_nondominated_objective_vectors=len(bf),
        nsga2_best_each_objective=dict(zip(NAMES,[min(p[k] for p in af)*bounds[k] for k in range(3)])),
        hybrid_best_each_objective=dict(zip(NAMES,[min(p[k] for p in bf)*bounds[k] for k in range(3)])),
        dispatching_baselines={r:dict(objectives=dict(zip(NAMES,s)),hypervolume=dispatch_hv[r])
                               for r,s in dispatch.items()},
        note="One development instance and one seed; not final held-out evidence. Best objectives may be different policies.")
    (out_dir/"comparison_summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    x=sorted(checkpoints)
    fig,ax=plt.subplots(figsize=(9,5),layout="constrained")
    ax.plot(x,[av[i] for i in x],label="NSGA-II",color="#2563a6",lw=2)
    ax.plot(x,[bv[i] for i in x],label="RF-assisted NSGA-II",color="#b75f16",lw=2)
    if warmup>0:
        ax.axvline(warmup,ls="--",color="gray",label="End of warm-up")
    ax.set(xlabel="Exact fitness evaluations",ylabel="Normalised hypervolume (higher is better)",
           title="Development-run hypervolume convergence")
    ax.grid(alpha=.2); ax.legend()
    fig.savefig(out_dir/"hypervolume_convergence.png",dpi=180); plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(13,4.5),layout="constrained")
    for ax,(i,j) in zip(axes,((0,1),(0,2),(1,2))):
        for front,color,label in ((af,"#2563a6","NSGA-II"),(bf,"#b75f16","RF-assisted")):
            ax.scatter([p[i]*bounds[i] for p in front],[p[j]*bounds[j] for p in front],
                       color=color,label=label,alpha=.7,s=18)
        ax.set_xlabel(LABELS[i]); ax.set_ylabel(LABELS[j]); ax.grid(alpha=.2)
    axes[0].legend()
    fig.suptitle("Projections of the three-objective non-dominated archives (lower is better)")
    fig.savefig(out_dir/"pareto_comparison.png",dpi=180); plt.close(fig)
    with (hybrid_dir/"history.csv").open(newline="",encoding="utf-8") as f:
        errors=[r for r in csv.DictReader(f) if r.get("mode")=="screened"]
    if errors:
        error_rows=[dict(generation=int(r["generation"]),
            exact_evaluations=int(r["exact_evaluations"]),
            selected_predictions=int(r["predicted_selected"])+int(r["exploration_selected"]),
            **{f"mae_{k}":float(r[f"mae_{k}"]) for k in NAMES})
            for r in errors]
        write_csv(out_dir/"prediction_errors.csv",error_rows)
        fig,ax=plt.subplots(figsize=(9,5),layout="constrained")
        for k,name in enumerate(NAMES):
            ax.plot([r["exact_evaluations"] for r in error_rows],
                    [r[f"mae_{name}"]/bounds[k] for r in error_rows],
                    label=LABELS[k])
        ax.set(xlabel="Exact fitness evaluations",ylabel="MAE / common objective bound",
               title="Random Forest prediction error on selected, exactly evaluated offspring")
        ax.legend(); ax.grid(alpha=.2)
        fig.savefig(out_dir/"prediction_errors.png",dpi=180); plt.close(fig)
    print(json.dumps(summary,indent=2))
    print(f"Saved comparison to {out_dir}")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline",type=Path,default=Path("results/nsga2/t0p25_b1p5_m3_n10_r0_p100_b10000_s42"))
    p.add_argument("--hybrid",type=Path,default=Path("results/hybrid/t0p25_b1p5_m3_n10_r0_p100_b10000_s42_depthNone"))
    p.add_argument("--data-dir",type=Path,default=Path("data"))
    p.add_argument("--output-dir",type=Path,default=Path("results/comparison/development_seed42"))
    p.add_argument("--interval",type=int,default=100)
    a=p.parse_args()
    if a.interval<1:
        p.error("Interval must be positive")
    if a.output_dir.exists():
        p.error("Output folder already exists; specify a new --output-dir")
    compare(a.baseline,a.hybrid,a.data_dir,a.output_dir,a.interval)


if __name__=="__main__":
    main()
