"""CI scheduling dashboard — frozen final results and a development-only demonstration."""
from pathlib import Path
import json
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from dashboard_helpers import (LABELS,NAMES,METHODS,OBJECTIVE_NAMES,load_summary,
    comparison,make_task,load_frozen_run,verified_benchmark,replay,nominal_schedule,scenario_rows)
from src.protocol import split_ids
from src.benchmark import load_benchmark
from src.experiments import run_method,summarize
from run_development import policy_row
from src.data import MACHINES

ROOT=Path(__file__).resolve().parent
DATA=ROOT/"data"
FINAL=ROOT/"results/v2/final/jobs10_b2000"
st.set_page_config(page_title="CI | Risk-aware scheduling",layout="wide")
st.title("Risk-aware scheduling laboratory")
st.caption("10 jobs · 3 unrelated machines · benchmark-derived processing times and synthetic uncertainty")
page=st.sidebar.radio("View",["Results comparison","Frozen policy explorer","Development demonstration","Experiment protocol"])
regime_labels={"equal_evaluations":"Equal evaluations (2,000)","equal_runtime":"Equal runtime (4 s cutoff)"}
partition_labels={"search":"Search · 30 scenarios","unseen":"Unseen · 90 scenarios"}


def figure(fig):
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def hv_plot(rows):
    fig,ax=plt.subplots(figsize=(8,3.6))
    names=[NAMES[r["method"]] for r in rows]
    vals=[r["mean_hypervolume"] for r in rows]
    ax.barh(names,vals,color=["#127f78" if r["method"]=="RF Screening" else "#8ca5bb" for r in rows])
    ax.invert_yaxis(); ax.set_xlim(0,1.1**3); ax.set_xlabel("Mean normalized hypervolume (higher is better)")
    for i,v in enumerate(vals): ax.text(v+.015,i,f"{v:.4f}",va="center",fontsize=9)
    figure(fig)


def results(s):
    c1,c2=st.columns(2)
    partition=c1.selectbox("Scenario set",list(partition_labels),index=1,format_func=partition_labels.get)
    regime=c2.selectbox("Comparison budget",list(regime_labels),format_func=regime_labels.get)
    rows=comparison(s,partition,regime)
    rf,base=rows[-1],next(r for r in rows if r["method"]=="NSGA-II")
    a,b,c=st.columns(3)
    a.metric("RF mean hypervolume",f'{rf["mean_hypervolume"]:.4f}',f'{rf["mean_hypervolume"]-base["mean_hypervolume"]:+.4f} vs NSGA-II')
    b.metric("RF / NSGA-II actual runtime",f'{rf["mean_runtime_seconds"]/base["mean_runtime_seconds"]:.2f}×')
    c.metric("RF mean eligible evaluations",f'{rf["mean_eligible_evaluations"]:,.1f}')
    hv_plot(rows)
    metric_type=st.radio("Objective values",["Search-selected compromise policy","Componentwise minima"],horizontal=True)
    prefix="compromise" if metric_type.startswith("Search") else "best"
    out=[]
    for r in rows:
        out.append({"Method":NAMES[r["method"]],"Runs":r["runs"],"HV ↑":r["mean_hypervolume"],
            **{label+" ↓":r[f"mean_{prefix}_{k}"] for k,label in zip(OBJECTIVE_NAMES,LABELS)},
            "Actual runtime (s)":r["mean_runtime_seconds"],"Exact evaluations":r["mean_exact_evaluations"],
            "Eligible evaluations":r["mean_eligible_evaluations"]})
    st.dataframe(pd.DataFrame(out).round(4),hide_index=True)
    st.caption("FIFO and EDD are deterministic one-evaluation references. For runtime-limited methods, only policies completed before cutoff contribute to quality. Actual runtime includes operations finishing after cutoff.")
    if prefix=="best": st.warning("Componentwise minima can come from different policies; they are not one achievable schedule.")
    st.caption("Unseen and search hypervolume have separate input-only normalization bounds. Compare methods within one scenario set, not HV across sets.")
    st.subheader("Paired RF hypervolume differences")
    pairs=[r for r in s["paired_comparisons"] if r["partition"]==partition and r["regime"]==regime]
    st.dataframe(pd.DataFrame([{"Comparison":r["comparison"],"Mean difference":r["mean_hypervolume_difference"],
        "95% cluster CI low":r["cluster_bootstrap_ci_low"],"95% cluster CI high":r["cluster_bootstrap_ci_high"],
        "RF wins":r["rf_wins"],"Ties":r["ties"],"RF losses":r["rf_losses"]} for r in pairs]).round(6),hide_index=True)
    st.caption("Descriptive bootstrap over seven instance clusters. The 70 seed-instance pairs are not independent instances.")
    st.subheader("Random Forest prediction error (search only)")
    st.dataframe(pd.DataFrame([{"Objective":label,"MAE":rf["pooled_rf_mae_"+k],
        "Exploration-only MAE":rf["pooled_rf_exploration_mae_"+k]} for k,label in zip(OBJECTIVE_NAMES,LABELS)]).round(3),hide_index=True)
    st.caption(f'{rf["runs_with_rf_predictions"]}/{rf["runs"]} runs produced eligible predictions; '
               f'{rf["total_rf_prediction_count"]:,} predicted and exactly evaluated candidates. Errors are pre-evaluation search predictions, not independent test errors.')
    for name in ("final_comparison.csv","final_paired_comparisons.csv","final_summary.json"):
        path=FINAL/name
        if path.is_file(): st.download_button(f"Download {name}",path.read_bytes(),name)


def gantt(schedule,instance):
    fig, ax=plt.subplots(figsize=(10,3.2))
    colors=plt.get_cmap("tab20")
    jobs={j.job_id:i for i,j in enumerate(instance.jobs)}
    horizon=max(j.end for j in schedule)
    for m in MACHINES:
        for a,b in instance.downtime[m]:
            if a<horizon: ax.barh(m,min(b,horizon)-a,left=a,color="#b7bec7",alpha=.6,height=.76,hatch="//")
    for j in schedule:
        ax.barh(j.machine,j.end-j.start,left=j.start,color=colors(jobs[j.job_id]%20),height=.53,edgecolor="#333333",linewidth=.5)
        ax.text((j.start+j.end)/2,j.machine,j.job_id,ha="center",va="center",fontsize=8)
    ax.set_xlabel("Benchmark time units"); ax.set_ylabel("Machine"); ax.set_xlim(0,horizon*1.03)
    figure(fig)
    st.caption("Hatched grey = machine unavailability within the schedule horizon; coloured bars = non-preemptive jobs.")
    st.dataframe(pd.DataFrame([vars(j) for j in schedule]).round(2),hide_index=True)


def explorer(s):
    cfg=s["settings"]
    c1,c2=st.columns(2)
    instance=c1.selectbox("Evaluation instance",cfg["evaluation_instances"])
    method=c2.selectbox("Method",METHODS,index=5,format_func=NAMES.get)
    regime=c1.selectbox("Budget",list(regime_labels),format_func=regime_labels.get)
    seed=c2.selectbox("Final seed",cfg["final_seeds"],disabled=method in ("FIFO","EDD"))
    st.caption("Saved frozen policies only. No new optimisation or test-based policy selection.")
    task=make_task(cfg,instance,method,seed,regime)
    search,unseen,plan,testplan=load_frozen_run(FINAL,task,cfg)
    st.write(f'Frozen search front: {len(search["pareto"])} policies. Search-selected compromise: evaluation {search["summary"]["compromise_evaluation"]}.')
    scope=st.radio("Plot objectives",list(partition_labels),format_func=partition_labels.get,horizontal=True)
    rows=search["pareto"] if scope=="search" else unseen["policies"]
    df=pd.DataFrame(rows)
    fig,ax=plt.subplots(figsize=(7,4))
    sc=ax.scatter(df.makespan,df.weighted_tardiness,c=df.tail_weighted_tardiness,cmap="viridis",s=55)
    chosen=search["summary"]["compromise_evaluation"]
    cp=df[df.evaluation==chosen].iloc[0]
    ax.scatter(cp.makespan,cp.weighted_tardiness,marker="*",s=170,facecolors="none",edgecolors="black",label="Search compromise")
    ax.set_xlabel(LABELS[0]); ax.set_ylabel(LABELS[1]); ax.legend()
    fig.colorbar(sc,ax=ax,label=LABELS[2]); figure(fig)
    st.caption("All plotted policies were nondominated on search. On unseen scenarios some may become dominated.")
    st.dataframe(df[["evaluation",*OBJECTIVE_NAMES]].round(3),hide_index=True)
    ids=[r["evaluation"] for r in search["pareto"]]
    ident=st.selectbox("Inspect frozen policy (search evaluation index)",ids,index=ids.index(chosen),
                       format_func=lambda i:f"{i} — search compromise" if i==chosen else str(i))
    a=next(r for r in search["pareto"] if r["evaluation"]==ident)
    b=next(r for r in unseen["policies"] if r["evaluation"]==ident)
    st.dataframe(pd.DataFrame([{"Objective":label,"Search (30)":a[k],"Unseen (90)":b[k]} for k,label in zip(OBJECTIVE_NAMES,LABELS)]).round(3),hide_index=True)
    with st.expander("Chromosome: order and machine assignment"):
        st.write(" → ".join(json.loads(a["order"])))
        st.json(json.loads(a["assignment"]))
    view=st.radio("Schedule / risk details",["Nominal timetable","Search scenario","Unseen scenario"],horizontal=True)
    part="unseen" if view=="Unseen scenario" else "search"
    bench=verified_benchmark(DATA,instance,part,plan,testplan)
    if view=="Nominal timetable":
        gantt(nominal_schedule(bench,a),bench.nominal)
        st.caption("Nominal display only; not included in the three fitness objectives.")
    else:
        result=replay(bench,b if part=="unseen" else a)
        scrows=scenario_rows(result)
        st.subheader(f"Risk tail: worst {len(result.tail_scenario_ids)} of {len(result.scenarios)} scenarios")
        st.dataframe(pd.DataFrame(scrows).sort_values("weighted_tardiness",ascending=False).round(3),hide_index=True)
        ids=[r.scenario_id for r in result.scenarios]
        sid=st.selectbox("Scenario to decode",ids,index=ids.index(result.tail_scenario_ids[0]))
        scenario=next(r for r in result.scenarios if r.scenario_id==sid)
        gantt(scenario.schedule,dict(bench.scenarios)[sid])


def development(s):
    cfg=s["settings"]
    st.info("Development-only demonstration. Outputs stay in memory and do not replace any final experiment file.")
    instance=st.selectbox("Development instance",split_ids(DATA)["development"])
    method=st.selectbox("Demonstration method",METHODS,index=5,format_func=NAMES.get)
    seed=st.number_input("Demonstration seed",min_value=0,max_value=2**31-1,value=42,step=1)
    budget=st.selectbox("Exact evaluation budget (deterministic references use 1)",[750,1000,2000])
    if st.button("Run development demonstration"):
        with st.spinner("Evaluating 30 search scenarios for each accepted candidate…"):
            bench=load_benchmark(instance,DATA)
            if bench.split!="development": raise ValueError("Development instances only")
            run,aux=run_method(bench,method,cfg["population_size"],budget,int(seed),cfg["mutation_rate"],
                               cfg["swap_probability"],cfg["pool_multiplier"],cfg["trees"],cfg["max_depth"])
            st.session_state["demo"]=(instance,method,int(seed),budget,summarize(bench,method,run,aux),
                                      [policy_row(p,bench.nominal) for p in run.comparison_pareto])
    record=st.session_state.get("demo")
    if record and record[:4]==(instance,method,int(seed),budget):
        _,_,_,_,summary,rows=record
        st.write({k:summary[k] for k in ("hypervolume","exact_evaluations","scenario_decodes","runtime_seconds","pareto_policies")})
        st.dataframe(pd.DataFrame(rows)[["evaluation",*OBJECTIVE_NAMES]].round(3),hide_index=True)
        row=rows[st.selectbox("Inspect development policy",range(len(rows)),format_func=lambda i:str(rows[i]["evaluation"]))]
        bench=load_benchmark(instance,DATA); gantt(nominal_schedule(bench,row),bench.nominal)


def protocol(s):
    c=s["settings"]
    st.subheader("Frozen experiment configuration")
    st.json({k:c[k] for k in ("population_size","mutation_rate","swap_probability","pool_multiplier","trees","evaluation_budget","time_limit_seconds","fixed_method_parameters","validation_seeds","final_seeds")})
    st.write(f'{s["task_count"]:,} algorithm runs · {s["actual_search_evaluations"]:,} exact searches · '
             f'{s["actual_search_scenario_decodes"]:,} search scenario decodes · {s["unseen_policy_evaluations"]:,} frozen policies replayed · {s["unseen_scenario_decodes"]:,} unseen decodes')
    st.markdown("**Objectives:** mean makespan; mean total weighted tardiness; mean of the worst 10% total weighted tardiness outcomes (3/30 search or 9/90 unseen). All minimized.")
    st.markdown("**Procedure:** tune on validation search instances → freeze settings → run final search → freeze Pareto policy sets → replay on unseen scenarios. RF predicts all three objectives to screen proposals; every accepted candidate receives exact fitness.")
    for note in s["notes"]: st.write("• "+note)
    st.caption("Processing-time factors 0.8–1.2 are derived from source benchmark times; scenario factors 0.85–1.15 and additional downtime are synthetic uncertainty, not observed field measurements.")


try:
    summary=load_summary(FINAL)
    {"Results comparison":results,"Frozen policy explorer":explorer,
     "Development demonstration":development,"Experiment protocol":protocol}[page](summary)
except (OSError,ValueError,KeyError,TypeError) as e:
    st.error(f"Unable to display the requested data: {e}")
    st.caption("Check that version 2 result files and checkpoints are still in their original locations. Do not regenerate or overwrite the frozen final experiment.")
