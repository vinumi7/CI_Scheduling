"""Descriptive final summaries and paired instance-cluster bootstrap intervals."""
from statistics import mean, median, stdev
from random import Random
from itertools import product
from src.final_protocol import REGIMES,REFERENCES,OPTIMISERS
from src.experiments import METHODS
from src.objectives import OBJECTIVE_NAMES

METRICS=("hypervolume","runtime_seconds","exact_evaluations","eligible_evaluations","pareto_policies",
          *(f"best_{k}" for k in OBJECTIVE_NAMES),*(f"compromise_{k}" for k in OBJECTIVE_NAMES))
RF_METRICS=(*(f"rf_mae_{k}" for k in OBJECTIVE_NAMES),
            *(f"rf_exploration_mae_{k}" for k in OBJECTIVE_NAMES))


def group_rows(rows,config,regime,method):
    expected={(i,None) for i in config["evaluation_instances"]} if method in REFERENCES else set(
        product(config["evaluation_instances"],config["final_seeds"]))
    scope="reference" if method in REFERENCES else regime
    result=[r for r in rows if r["regime"]==scope and r["method"]==method]
    if len(result)!=len(expected) or {(r["instance"],r["seed"]) for r in result}!=expected:
        raise ValueError(f"Missing or duplicate results for {regime}/{method}")
    return result


def aggregate(rows,config,partition):
    table=[]
    for regime,method in product(REGIMES,METHODS):
        rr=group_rows(rows,config,regime,method)
        row=dict(partition=partition,regime=regime,method=method,runs=len(rr),
                 instances=len(config["evaluation_instances"]))
        metrics=METRICS+ (("unseen_policy_evaluations","unseen_scenario_decodes","unseen_evaluation_seconds") if partition=="unseen" else ())
        for k in metrics:
            vals=[r[k] for r in rr if r.get(k) is not None]
            row[f"mean_{k}"]=mean(vals) if vals else None
            row[f"std_{k}"]=stdev(vals) if len(vals)>1 else None
            row[f"median_{k}"]=median(vals) if vals else None
        for k in ("rf_prediction_count","rf_exploration_prediction_count"):
            row["total_"+k]=sum(r.get(k,0) for r in rr)
        for k in RF_METRICS:
            count="rf_exploration_prediction_count" if "exploration" in k else "rf_prediction_count"
            vals=[(r[k],r[count]) for r in rr if r.get(k) is not None and r.get(count,0)>0]
            row["pooled_"+k]=sum(v*n for v,n in vals)/sum(n for _,n in vals) if vals else None
        row["runs_with_rf_predictions"]=sum(r.get("rf_prediction_count",0)>0 for r in rr)
        table.append(row)
    return table


def quantile(sorted_values,q):
    pos=(len(sorted_values)-1)*q
    lo=int(pos); hi=min(lo+1,len(sorted_values)-1)
    return sorted_values[lo]+(pos-lo)*(sorted_values[hi]-sorted_values[lo])


def cluster_interval(instance_differences, seed=28701,repeats=10000):
    rng=Random(seed)
    vals=list(instance_differences)
    if not vals:
        raise ValueError("No paired clusters")
    boot=sorted(mean(rng.choices(vals,k=len(vals))) for _ in range(repeats))
    return quantile(boot,.025),quantile(boot,.975)


def paired(rows,config,partition):
    result=[]
    # Four prespecified RF comparisons. Positive difference = higher hypervolume for RF.
    alternatives=("NSGA-II","Random Screening","Random Search","FIFO","EDD")
    for regime,other in product(REGIMES,alternatives):
        rf=group_rows(rows,config,regime,"RF Screening")
        base=group_rows(rows,config,regime,other)
        b={(r["instance"],r["seed"]):r for r in base}
        differences=[]
        per_instance={i:[] for i in config["evaluation_instances"]}
        for r in rf:
            baseline=b[r["instance"],None if other in REFERENCES else r["seed"]]
            diff=r["hypervolume"]-baseline["hypervolume"]
            differences.append(diff)
            per_instance[r["instance"]].append(diff)
        clusters=[mean(v) for v in per_instance.values()]
        lo,hi=cluster_interval(clusters)
        result.append(dict(partition=partition,regime=regime,comparison="RF Screening minus "+other,
            paired_runs=len(differences),instance_clusters=len(clusters),mean_hypervolume_difference=mean(clusters),
            cluster_bootstrap_ci_low=lo,cluster_bootstrap_ci_high=hi,
            rf_wins=sum(d>1e-12 for d in differences),ties=sum(abs(d)<=1e-12 for d in differences),
            rf_losses=sum(d< -1e-12 for d in differences)))
    return result
