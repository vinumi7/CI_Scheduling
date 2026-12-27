"""Run frozen equal-evaluation and equal-runtime searches; never read unseen data."""
import argparse
from pathlib import Path
from run_development import write_csv
from src.benchmark import load_benchmark
from src.final_protocol import (DEFAULT_FINAL,DEFAULT_VALIDATION,build_plan,tasks,ensure_plan,
    checkpoint_name,verify_checkpoint,execute_search,save_search,freeze_search)
from src.final_summary import aggregate,paired

ROOT=Path(__file__).resolve().parent


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir",type=Path,default=Path("data"))
    p.add_argument("--validation-dir",type=Path,default=DEFAULT_VALIDATION)
    p.add_argument("--output-dir",type=Path,default=DEFAULT_FINAL)
    p.add_argument("--plan-only",action="store_true")
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    plan=build_plan(a.data_dir,a.validation_dir,ROOT)
    c=plan["config"]; task_list=list(tasks(c))
    print(f"Verified frozen validation; {len(task_list)} final tasks (14 references, 280 evaluation-budget, 280 timed)",flush=True)
    print(f"Population {c['population_size']}; mutation {c['mutation_rate']}; pool {c['pool_multiplier']}x; "
          f"budget {c['evaluation_budget']}; time cutoff {c['time_limit_seconds']}s; trees {c['trees']}",flush=True)
    if a.plan_only:
        return
    out=a.output_dir
    ensure_plan(out,plan,a.resume)
    if (out/"search_frozen.json").exists():
        p.error("All search policies already frozen. Proceed to run_stress_tests.py.")
    cache={}; rows=[]
    for i,task in enumerate(task_list,1):
        folder=out/checkpoint_name(task)
        if folder.exists():
            saved=verify_checkpoint(folder,task,plan)
        else:
            ident=task["instance"]
            if ident not in c["evaluation_instances"]:
                raise ValueError("Refusing non-evaluation instance")
            if ident not in cache:
                cache[ident]=load_benchmark(ident,a.data_dir)
            b=cache[ident]
            print(f"{i}/{len(task_list)} | {task['regime']} | {task['method']} | {ident} | seed={task['seed']}",flush=True)
            run,aux,summary=execute_search(task,c,b)
            saved=save_search(task,plan,out,b,run,aux,summary)
            print(f"  HV={summary['hypervolume']:.6f}; eligible={summary['eligible_evaluations']}; "
                  f"runtime={summary['runtime_seconds']:.3f}s",flush=True)
        rows.append({**task,**saved["summary"]})
    write_csv(out/"search_runs.csv",rows)
    write_csv(out/"search_summary.csv",aggregate(rows,c,"search"))
    write_csv(out/"search_paired_comparisons.csv",paired(rows,c,"search"))
    freeze_search(out,plan,task_list)
    print("SEARCH COMPLETE — all 574 policy sets frozen. No unseen scenarios evaluated.",flush=True)


if __name__=="__main__":
    main()
