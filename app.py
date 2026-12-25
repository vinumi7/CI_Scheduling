"""CI scheduling dashboard: saved experimental results and a development-only live demo."""
from pathlib import Path
import json
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from dashboard_helpers import (OBJECTIVES,LABELS,METHODS,read_json,decode_policy,
                               gantt,pareto_plot,result_frame,compromise,result_hv)
from src.benchmark import load_benchmark
from src.nsga2 import run_nsga2
from src.hybrid import run_hybrid
from run_stress_tests import load_stress

ROOT=Path(__file__).resolve().parent
DATA=ROOT/"data"
FINAL=ROOT/"results"/"final"/"jobs10_p100_b2000"
STRESS=ROOT/"results"/"stress"/"jobs10_p100_b2000"
DEV=ROOT/"results"/"comparison"/"development_seed42"

st.set_page_config(page_title="CI | Scheduling laboratory",layout="wide",page_icon="📊")
st.markdown("""<style>
.block-container {padding-top: 2rem; max-width: 1500px;}
[data-testid="stMetric"] {background: #f0f5f7; border-radius: 10px; padding: 12px 15px;}
[data-testid="stMetricValue"] {font-size: 1.65rem;}
h1,h2,h3 {letter-spacing: -0.025em;}
</style>""",unsafe_allow_html=True)


def chart(fig):
    st.pyplot(fig)
    plt.close(fig)


def show_image(path,caption):
    if path.is_file():
        st.image(str(path),caption=caption)
    else:
        st.caption(f"Result not yet available: {path.name}")


def export_table(df,name):
    st.download_button(f"Download {name}",df.to_csv(index=False).encode(),f"{name}.csv","text/csv")


def need(path):
    if not path.is_file():
        st.warning(f"Missing saved result: {path.relative_to(ROOT)}. Complete the corresponding experiment first.")
        return False
    return True


def summary_page():
    st.title("Scheduling laboratory")
    st.caption("Three parallel machines · 10 jobs · multi-objective scheduling under disruption")
    if not need(FINAL/"final_summary.json"):
        return
    f=read_json(FINAL/"final_summary.json")
    a,b=(f["descriptions"][m] for m in ("nsga2","hybrid"))
    change=100*(b["hypervolume"]["mean"]/a["hypervolume"]["mean"]-1)
    cols=st.columns(4)
    cols[0].metric("Paired runs",f["paired_runs"])
    cols[1].metric("NSGA-II mean HV",f"{a['hypervolume']['mean']:.6f}")
    cols[2].metric("Hybrid mean HV",f"{b['hypervolume']['mean']:.6f}",f"{change:+.3f}%")
    cols[3].metric("Hybrid runtime / baseline",f"{b['runtime_seconds']['mean']/a['runtime_seconds']['mean']:.1f}×")
    st.subheader("Held-out evaluation")
    rows=[]
    for label,key in [("Mean normalised hypervolume ↑","hypervolume"),("Mean best makespan ↓","best_makespan"),
                      ("Mean best weighted tardiness ↓","best_weighted_tardiness"),
                      ("Mean best direct waiting ↓","best_direct_waiting"),("Mean runtime (s) ↓","runtime_seconds"),
                      ("Mean non-dominated policies","pareto_policies")]:
        rows.append({"Metric":label,"NSGA-II":a[key]["mean"],"RF-assisted":b[key]["mean"]})
    st.dataframe(pd.DataFrame(rows).round(6),hide_index=True,use_container_width=True)
    st.caption("Individual objective minima may come from different policies. Hypervolume is higher-is-better; objectives and runtime are lower-is-better.")
    c1,c2=st.columns(2)
    c1.metric("Search HV wins — hybrid",f"{f['hybrid_hv_wins']}/{f['paired_runs']}")
    c2.metric("Target attained — standard / hybrid",f"{a['target_attainment']['attained']} / {b['target_attainment']['attained']}")
    diff=f["instance_level_paired_hypervolume_difference"]
    st.info(f"Instance-level mean paired HV difference: {diff['mean']:.6f}; bootstrap 95% interval "
            f"[{diff['bootstrap_95_percent_interval'][0]:.6f}, {diff['bootstrap_95_percent_interval'][1]:.6f}]. "
            "Seven instance-level means, not 70 independent instances.")
    l,r=st.columns(2)
    with l:show_image(FINAL/"mean_convergence.png","Mean convergence at matched exact evaluation budgets")
    with r:show_image(FINAL/"instance_hv_differences.png","Paired instance-level differences")
    if (STRESS/"stress_final_summary.json").is_file():
        s=read_json(STRESS/"stress_final_summary.json")
        st.subheader("Independent stress assessment")
        c=st.columns(4)
        c[0].metric("Policies replayed",f"{s['total_policies_replayed']:,}")
        c[1].metric("Modified-calendar decodes",f"{s['total_modified_scenario_decodes']:,}")
        c[2].metric("Hybrid stress HV wins",f"{s['hybrid_hv_wins']}/{s['paired_runs']}")
        d=s["descriptions"]
        ah,bh=(d[m]["stress_hypervolume"]["mean"] for m in ("nsga2","hybrid"))
        c[3].metric("Hybrid mean stress HV",f"{bh:.6f}",f"{100*(bh/ah-1):+.3f}%")
        st.dataframe(pd.DataFrame([{
            "Metric":label,"NSGA-II":d["nsga2"][key]["mean"],"RF-assisted":d["hybrid"][key]["mean"]}
            for label,key in [("Stress hypervolume ↑","stress_hypervolume"),
            *[(f"Compromise mean {label} ↓",f"compromise_mean_{k}") for k,label in zip(OBJECTIVES,LABELS)]]]
            ).round(6),hide_index=True,use_container_width=True)
        st.caption("Stress hypervolume uses its own common normalisation bounds. Compare methods within the stress evaluation only.")
        show_image(STRESS/"compromise_severity.png","Frozen compromise schedules by disruption severity")
        show_image(STRESS/"stress_hv_differences.png","Stress hypervolume differences by instance")


def schedule_page():
    st.title("Schedule explorer")
    st.caption("Replay saved policies without changing the frozen experimental results.")
    if not need(FINAL/"frozen_config.json"):
        return
    plan=read_json(FINAL/"frozen_config.json")
    c=st.columns(3)
    ident=c[0].selectbox("Held-out instance",plan["final_ids"])
    seed=c[1].selectbox("Random seed",plan["final_seeds"])
    method=c[2].selectbox("Algorithm",list(METHODS),format_func=METHODS.get)
    rel=Path("runs")/ident/f"seed{seed}"/method
    folder=FINAL/rel
    if not need(folder/"compromise_policy.json"):
        return
    choice=st.radio("Policy",["Frozen compromise","Search Pareto policy"],horizontal=True)
    if choice=="Frozen compromise":
        policy=read_json(folder/"compromise_policy.json")
    else:
        front=pd.read_csv(folder/"pareto_front.csv")
        index=st.selectbox("Saved evaluation",front["evaluation"].tolist())
        policy=front.loc[front["evaluation"]==index].iloc[0].to_dict()
        st.caption("Diagnostic inspection only; the saved compromise is not changed.")
    mode=st.radio("Calendar set",["Search calendars","Independent stress calendars"],horizontal=True)
    b=load_benchmark(ident,DATA) if mode=="Search calendars" else load_stress(ident,DATA)
    scenario=st.selectbox("Calendar", [i for i,_ in b.scenarios])
    inst=dict(b.scenarios)[scenario]
    schedule,scores,table=decode_policy(inst,policy["order"],policy["assignment"])
    c=st.columns(3)
    for box,name,value in zip(c,LABELS,scores):
        box.metric(name,f"{value:,.2f}")
    st.caption(f"Evaluation {int(policy['evaluation'])} · {scenario} · Feasibility checks passed")
    chart(gantt(inst,schedule))
    st.dataframe(table.round(2),hide_index=True,use_container_width=True)
    export_table(table,"decoded_schedule")


def pareto_page():
    st.title("Pareto and convergence")
    if not need(FINAL/"frozen_config.json"):
        return
    plan=read_json(FINAL/"frozen_config.json")
    c=st.columns(2)
    ident=c[0].selectbox("Held-out instance",plan["final_ids"],key="p_instance")
    seed=c[1].selectbox("Paired seed",plan["final_seeds"],key="p_seed")
    mode=st.radio("Evaluation type",["Search","Independent stress"],horizontal=True)
    root=FINAL if mode=="Search" else STRESS
    fname="pareto_front.csv" if mode=="Search" else "stress_pareto_front.csv"
    frames={}
    for method in METHODS:
        path=root/"runs"/ident/f"seed{seed}"/method/fname
        if not need(path):return
        frames[method]=pd.read_csv(path)
    cols=OBJECTIVES if mode=="Search" else tuple(f"stress_mean_{k}" for k in OBJECTIVES)
    chart(pareto_plot(frames,cols))
    st.caption("Each dot is a non-dominated policy on all three objectives; a 2D projection may hide third-objective trade-offs.")
    if mode=="Search":
        cv={}
        for m in METHODS:
            r=pd.read_csv(FINAL/"runs"/ident/f"seed{seed}"/m/"convergence.csv")
            cv[METHODS[m]]=r.set_index("exact_evaluations")["hypervolume"]
        st.subheader("Paired convergence")
        st.line_chart(pd.DataFrame(cv))
    for method,df in frames.items():
        with st.expander(f"{METHODS[method]} · {len(df)} Pareto policies"):
            st.dataframe(df,hide_index=True,use_container_width=True)
            export_table(df,f"{method}_{mode.split()[0].lower()}_pareto")
    if mode=="Search":
        p=FINAL/"runs"/ident/f"seed{seed}"/"hybrid"/"history.csv"
        history=pd.read_csv(p)
        errors=history.loc[history["mode"]=="screened",["exact_evaluations",
            "mae_makespan","mae_weighted_tardiness","mae_direct_waiting"]]
        if not errors.empty:
            st.subheader("RF prediction error")
            st.caption("Mean absolute error on selected and exactly evaluated candidates; units differ by objective.")
            st.dataframe(errors.round(3),hide_index=True,use_container_width=True)
            updates=read_json(p.parent/"model_updates.json")
            with st.expander("Model training events"):
                st.dataframe(pd.DataFrame(updates),hide_index=True,use_container_width=True)


def data_page():
    st.title("Benchmark data")
    path=DATA/"processed"/"manifest.csv"
    if not need(path):return
    manifest=pd.read_csv(path)
    subset=manifest[manifest["num_jobs"]==10]
    st.caption("Primary experiment: ten jobs. Original benchmark processing durations retained; machine calendars differ.")
    st.dataframe(subset.groupby("split").size().rename("Instances").reset_index(),hide_index=True)
    split=st.selectbox("Partition",["development","validation","evaluation"])
    ident=st.selectbox("Instance",subset.loc[subset["split"]==split,"instance_id"].tolist())
    b=load_benchmark(ident,DATA)
    i=b.scenarios[0][1]
    st.subheader("Job information")
    st.dataframe(pd.DataFrame([{"Job":j.job_id,"Release":j.release,"Due":j.due,"Weight":j.weight,
                                **j.processing} for j in i.jobs]),hide_index=True,use_container_width=True)
    scenario=st.selectbox("Search calendar",[name for name,_ in b.scenarios],key="data_cal")
    i=dict(b.scenarios)[scenario]
    st.subheader("Unavailable periods")
    rows=[{"Machine":m,"Start":a,"End":b,"Duration":b-a} for m,iv in i.downtime.items() for a,b in iv]
    if rows:st.dataframe(pd.DataFrame(rows),hide_index=True,use_container_width=True)
    else:st.info("No unavailable periods in this calendar.")
    st.caption("Synthetic disruption calendars are modelling assumptions, not observed factory breakdowns.")


def live_page():
    st.title("Live development demo")
    st.caption("Run the actual optimisation engines on development data only. This does not modify frozen results.")
    path=DATA/"processed"/"manifest.csv"
    if not need(path):return
    manifest=pd.read_csv(path)
    ids=manifest.loc[(manifest["num_jobs"]==10)&(manifest["split"]=="development"),"instance_id"].tolist()
    with st.form("demo"):
        c=st.columns(3)
        ident=c[0].selectbox("Development instance",ids)
        seed=int(c[1].number_input("Seed",min_value=0,max_value=1000000,value=42))
        budget=c[2].selectbox("Exact budget per method",[800,1000,2000],index=0)
        choice=st.selectbox("Algorithm",["Both","NSGA-II","RF-assisted NSGA-II"])
        go=st.form_submit_button("Run optimisation",type="primary")
    if go:
        b=load_benchmark(ident,DATA)
        if b.split!="development":raise ValueError("Development instances only")
        methods=list(METHODS) if choice=="Both" else [m for m in METHODS if METHODS[m]==choice]
        results={}
        with st.spinner("Running exact evaluations and, if selected, Random Forest screening…"):
            for method in methods:
                results[method]=(run_nsga2(b,100,budget,seed) if method=="nsga2" else
                                 run_hybrid(b,100,budget,seed).run)
        st.session_state["live_results"]=(ident,seed,budget,results)
    if "live_results" not in st.session_state:return
    ident,seed,budget,results=st.session_state["live_results"]
    b=load_benchmark(ident,DATA)
    st.success(f"Completed: {ident}, seed {seed}, {budget:,} exact evaluations per method.")
    table=pd.DataFrame([{"Algorithm":METHODS[m],"Hypervolume":result_hv(r,b),"Runtime (s)":r.seconds,
                        "Exact evaluations":len(r.archive),"Scenario decodes":7*len(r.archive),
                        "Pareto policies":len(r.pareto)} for m,r in results.items()])
    st.dataframe(table.round(6),hide_index=True,use_container_width=True)
    chart(pareto_plot({m:result_frame(r,b.scenarios[0][1]) for m,r in results.items()}))
    method=st.selectbox("View live compromise",list(results),format_func=METHODS.get)
    p=compromise(results[method],b)
    i=b.scenarios[0][1]
    schedule,scores,df=decode_policy(i,p.chromosome.order,p.chromosome.assignment(i))
    chart(gantt(i,schedule))
    st.dataframe(df.round(2),hide_index=True,use_container_width=True)
    export_table(df,"live_nominal_schedule")


with st.sidebar:
    st.markdown("## CI Scheduling")
    st.caption("Experimental dashboard")
    page=st.radio("Explore",["Results overview","Schedule explorer","Pareto & convergence",
                             "Benchmark data","Live development demo"],label_visibility="collapsed")
    st.divider()
    st.caption("Fixed final results · 2,000 exact evaluations · 7 held-out instances · 10 paired seeds")
try:
    {"Results overview":summary_page,"Schedule explorer":schedule_page,
     "Pareto & convergence":pareto_page,"Benchmark data":data_page,
     "Live development demo":live_page}[page]()
except (ValueError,KeyError,FileNotFoundError,TypeError) as e:
    st.error(f"Unable to load or evaluate the requested result: {e}")
