"""Synthetic protocol tests: never evaluate actual held-out benchmark instances."""
from pathlib import Path
from tempfile import TemporaryDirectory
from itertools import product
import unittest

from src.benchmark import Benchmark
from src.data import Instance,Job,MACHINES
from src.final_protocol import (tasks,execute_search,save_search,freeze_search,
    verify_search_freeze,checkpoint_name,verify_checkpoint,verify_validation)
from src.final_summary import aggregate,paired
from src.protocol import atomic_json,read_json
from run_development import write_csv
from run_stress_tests import evaluate_set
from run_validation import build_plan,stage_a_configs,stage_b_configs,make_tasks,rank_a,rank_b,freeze

ROOT=Path(__file__).resolve().parents[1]


def fake_benchmark(partition):
    jobs=tuple(Job(f"J{i:02}",float(i%3),20.+i,1.+i%3,
                   {m:float(i+2+j) for j,m in enumerate(MACHINES)}) for i in range(1,11))
    downtime={m:() for m in MACHINES}
    nominal=Instance(jobs,downtime)
    n=30 if partition=="search" else 90
    # Alphabetical ID and deterministic durations; artificial test data only.
    cases=tuple((f"{partition}_{i}",Instance(tuple(
        Job(j.job_id,j.release,j.due,j.weight,{m:p*(0.9+0.002*i) for m,p in j.processing.items()})
        for j in jobs),downtime)) for i in range(1,n+1))
    return Benchmark("synthetic_case","evaluation",cases,nominal,partition)


class FinalTests(unittest.TestCase):
    def test_task_counts(self):
        c=dict(evaluation_instances=[str(i) for i in range(7)],final_seeds=list(range(10)))
        ts=list(tasks(c))
        self.assertEqual(len(ts),574)
        self.assertEqual(sum(t["regime"]=="reference" for t in ts),14)
        self.assertEqual(sum(t["regime"]=="equal_evaluations" for t in ts),280)
        self.assertEqual(sum(t["regime"]=="equal_runtime" for t in ts),280)
        self.assertEqual(len({checkpoint_name(t) for t in ts}),574)
        self.assertEqual(ts,list(tasks(c)))

    def test_validation_freeze_integrity_synthetic_scores(self):
        # Test recomputation using artificial validation-summary values; no search or test runs.
        plan=build_plan(ROOT/"data",False,ROOT)
        def artificial(t):
            return {**t,"exact_evaluations":2000,"eligible_evaluations":2000,
                "scenario_decodes":60000,"stop_reason":"evaluation_budget",
                "hypervolume":.7,"runtime_seconds":3.1}
        a_rows=[artificial(t) for t in make_tasks(plan,stage_a_configs(plan),"stage_a")]
        a=rank_a(a_rows,plan)[0]
        b_rows=[artificial(t) for t in make_tasks(plan,stage_b_configs(plan,a),"stage_b")]
        b=rank_b(b_rows,plan)[0]
        with TemporaryDirectory() as d:
            out=Path(d)
            atomic_json(out/"plan.json",plan)
            write_csv(out/"validation_runs.csv",a_rows+b_rows)
            f=freeze(plan,a,b,out)
            atomic_json(out/"frozen_config.json",f)
            self.assertEqual(verify_validation(ROOT/"data",out,ROOT),f)
            f["population_size"]=100
            atomic_json(out/"frozen_config.json",f)
            with self.assertRaises(ValueError):
                verify_validation(ROOT/"data",out,ROOT)

    def test_synthetic_end_to_end(self):
        c=dict(evaluation_instances=["synthetic_case"],final_seeds=[1234],
            population_size=60,evaluation_budget=420,time_limit_seconds=.12,mutation_rate=.05,
            swap_probability=.2,pool_multiplier=3,trees=4,max_depth=None)
        ts=list(tasks(c))
        plan=dict(config=c,task_count=len(ts))
        search=fake_benchmark("search"); unseen=fake_benchmark("stress")
        with TemporaryDirectory() as d:
            out=Path(d); atomic_json(out/"final_plan.json",plan)
            sr=[]; ur=[]
            for task in ts:
                run,aux,s=execute_search(task,c,search)
                saved=save_search(task,plan,out,search,run,aux,s)
                sr.append({**task,**s})
                self.assertEqual(verify_checkpoint(out/checkpoint_name(task),task,plan),saved)
            write_csv(out/"search_runs.csv",sr)
            freeze_search(out,plan,ts)
            self.assertEqual(verify_search_freeze(out,plan)["status"],"search_policies_frozen")
            for task in ts:
                saved=read_json(out/checkpoint_name(task)/"checkpoint.json")
                row,policies,bounds=evaluate_set(unseen,saved)
                self.assertEqual(row["unseen_scenario_decodes"],90*len(saved["pareto"]))
                self.assertEqual(len(policies),len(saved["pareto"]))
                self.assertTrue(all(len(r["tail_scenarios"])==9 for r in policies))
                selected=next(r for r in policies if r["evaluation"]==saved["summary"]["compromise_evaluation"])
                self.assertEqual(row["compromise_makespan"],selected["makespan"])
                ur.append({**task,**row})
            self.assertEqual(len(aggregate(sr,c,"search")),12)
            self.assertEqual(len(aggregate(ur,c,"unseen")),12)
            self.assertEqual(len(paired(ur,c,"unseen")),10)
            # Mutation of any frozen policy checkpoint must be detected.
            target=out/checkpoint_name(ts[0])/"checkpoint.json"
            data=read_json(target); data["summary"]["hypervolume"]=.1
            atomic_json(target,data)
            with self.assertRaises(ValueError):
                verify_search_freeze(out,plan)


if __name__=="__main__":
    unittest.main()
