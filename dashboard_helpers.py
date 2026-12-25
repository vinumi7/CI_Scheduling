"""Read-only dashboard helpers. No tuning or optimisation of frozen policies."""
import json
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import pandas as pd
from src.data import MACHINES
from src.scheduler import decode
from src.objectives import evaluate
from src.fitness import validate_schedule
from src.metrics import objective_bounds, normalise, hypervolume

OBJECTIVES=("makespan","weighted_tardiness","direct_waiting")
LABELS=("Makespan","Weighted tardiness","Direct downtime waiting")
METHODS={"nsga2":"NSGA-II","hybrid":"RF-assisted NSGA-II"}
COLORS={"nsga2":"#3973AC","hybrid":"#159184"}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def decode_policy(instance, order, assignment):
    if isinstance(order,str):
        order=json.loads(order)
    if isinstance(assignment,str):
        assignment=json.loads(assignment)
    schedule=decode(instance,list(order),dict(assignment))
    validate_schedule(instance,schedule,list(order),dict(assignment))
    scores=evaluate(schedule)
    table=pd.DataFrame([{
        "Job":j.job_id,"Machine":j.machine,"Ready":j.ready,"Start":j.start,
        "Completion":j.end,"Duration":j.end-j.start,"Due":j.due,
        "Weight":j.weight,"Weighted tardiness":j.weight*max(0,j.end-j.due),
        "Downtime waiting":j.start-j.ready,
    } for j in schedule]).sort_values(["Machine","Start"])
    return schedule,scores,table


def gantt(instance,schedule):
    fig,ax=plt.subplots(figsize=(11,3.9),layout="constrained",facecolor="white")
    palette=plt.get_cmap("tab20")
    jobs=sorted(j.job_id for j in instance.jobs)
    job_color={j:palette(i%20) for i,j in enumerate(jobs)}
    positions={m:2-i for i,m in enumerate(MACHINES)}
    for m in MACHINES:
        y=positions[m]
        for a,b in instance.downtime[m]:
            ax.barh(y,b-a,left=a,height=.67,color="#F3C4C2",edgecolor="#B84E49",
                    hatch="//",linewidth=.6,alpha=.85,zorder=1)
    for j in schedule:
        y=positions[j.machine]
        ax.barh(y,j.end-j.start,left=j.start,height=.52,color=job_color[j.job_id],
                edgecolor="white",linewidth=.8,zorder=3)
        ax.text((j.start+j.end)/2,y,j.job_id,ha="center",va="center",
                fontsize=8,color="#142031",zorder=4)
    ax.set_yticks([positions[m] for m in MACHINES],MACHINES)
    ax.set_xlabel("Benchmark time units")
    ax.set_title("Feasible schedule and machine unavailability",loc="left",fontweight="semibold")
    ax.grid(axis="x",alpha=.2);ax.set_axisbelow(True)
    ax.spines[["top","right","left"]].set_visible(False)
    ax.legend(handles=[Patch(facecolor="#3973AC",label="Job processing"),
                       Patch(facecolor="#F3C4C2",edgecolor="#B84E49",hatch="//",label="Machine unavailable")],
              loc="upper center",bbox_to_anchor=(.5,-.19),ncol=2,frameon=False)
    ax.set_xlim(left=0)
    return fig


def pareto_plot(frames,columns=OBJECTIVES):
    fig,axes=plt.subplots(1,3,figsize=(12,4.2),layout="constrained",facecolor="white")
    for ax,(i,j) in zip(axes,((0,1),(0,2),(1,2))):
        for method,frame in frames.items():
            ax.scatter(frame[columns[i]],frame[columns[j]],s=23,alpha=.72,
                       color=COLORS[method],label=METHODS[method])
        ax.set_xlabel(LABELS[i]);ax.set_ylabel(LABELS[j]);ax.grid(alpha=.18)
        ax.spines[["top","right"]].set_visible(False)
    axes[0].legend(frameon=False,fontsize=8)
    fig.suptitle("Three-objective Pareto archive projections",fontweight="semibold")
    return fig


def result_frame(result,instance):
    return pd.DataFrame([{
        "evaluation":p.evaluation,"generation":p.generation,
        "order":json.dumps(p.chromosome.order),
        "assignment":json.dumps(p.chromosome.assignment(instance),sort_keys=True),
        **dict(zip(OBJECTIVES,p.objectives)),
    } for p in result.pareto])


def compromise(result,benchmark):
    bounds=objective_bounds(benchmark)
    instance=benchmark.scenarios[0][1]
    return min(result.pareto,key=lambda p:(sum(normalise(p.objectives,bounds)),
                                           p.chromosome.signature(instance),p.evaluation))


def result_hv(result,benchmark):
    bounds=objective_bounds(benchmark)
    return hypervolume([normalise(p.objectives,bounds) for p in result.pareto])
