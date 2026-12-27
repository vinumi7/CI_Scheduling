"""Dashboard helper tests; artificial policies only, never optimise held-out data."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from dashboard_helpers import make_task,load_frozen_run,replay,scenario_rows,nominal_schedule,comparison
from src.final_protocol import checkpoint_name,task_id
from src.experiments import METHODS
from src.protocol import atomic_json,file_hash,object_hash
from src.fitness import evaluate_policy,evaluate_frozen_policy,demo_policy
from src.objectives import OBJECTIVE_NAMES
from tests.test_final import fake_benchmark
import json


class DashboardTests(TestCase):
    def test_selection(self):
        c=dict(evaluation_instances=["synthetic_case"],final_seeds=[123])
        self.assertIsNone(make_task(c,"synthetic_case","FIFO",123,"equal_runtime")["seed"])
        self.assertEqual(make_task(c,"synthetic_case","FIFO",123,"equal_runtime")["regime"],"reference")
        self.assertEqual(make_task(c,"synthetic_case","RF Screening",123,"equal_runtime")["seed"],123)
        with self.assertRaises(ValueError):
            make_task(c,"development_case","RF Screening",123,"equal_runtime")

    def test_frozen_replay(self):
        c=dict(evaluation_instances=["synthetic_case"],final_seeds=[123])
        task=make_task(c,"synthetic_case","NSGA-II",123,"equal_evaluations")
        search,unseen=fake_benchmark("search"),fake_benchmark("stress")
        order,assignment=demo_policy(search.nominal)
        a,b=evaluate_policy(search,order,assignment),evaluate_frozen_policy(unseen,order,assignment)
        p=dict(evaluation=1,order=json.dumps(order),assignment=json.dumps(assignment),**dict(zip(OBJECTIVE_NAMES,a.objectives)))
        u={**p,**{"search_"+k:p[k] for k in OBJECTIVE_NAMES},**dict(zip(OBJECTIVE_NAMES,b.objectives)),
           "tail_scenarios":list(b.tail_scenario_ids)}
        with TemporaryDirectory() as d:
            folder=Path(d); plan={"config":c}
            atomic_json(folder/"final_plan.json",plan)
            path=checkpoint_name(task)/"checkpoint.json"
            atomic_json(folder/path,dict(task=task,plan_hash=object_hash(plan),pareto=[p]))
            key=file_hash(folder/path)
            atomic_json(folder/"search_frozen.json",dict(status="search_policies_frozen",
                final_plan_sha256=file_hash(folder/"final_plan.json"),checkpoint_sha256={str(path):key}))
            testplan=dict(search_frozen_sha256=file_hash(folder/"search_frozen.json"))
            atomic_json(folder/"unseen_plan.json",testplan)
            target=folder/"unseen_runs"/(task_id(task)+".json")
            record=dict(task=task,plan_hash=object_hash(testplan),search_checkpoint_sha256=key,policies=[u])
            atomic_json(target,record)
            stored, tested,_,_=load_frozen_run(folder,task,c)
            self.assertEqual(len(nominal_schedule(search,stored["pareto"][0])),10)
            self.assertEqual(sum(r["tail"] for r in scenario_rows(replay(search,p))),3)
            self.assertEqual(sum(r["tail"] for r in scenario_rows(replay(unseen,tested["policies"][0]))),9)
            bad={**u,"weighted_tardiness":u["weighted_tardiness"]+1000}
            with self.assertRaises(ValueError): replay(unseen,bad)
            record["policies"][0]["order"]="[]"
            atomic_json(target,record)
            with self.assertRaises(ValueError): load_frozen_run(folder,task,c)

    def test_comparison_scope(self):
        s={"unseen_summary":[dict(method=m,regime="equal_runtime") for m in METHODS]}
        self.assertEqual(len(comparison(s,"unseen","equal_runtime")),6)
        with self.assertRaises(ValueError): comparison(s,"unseen","equal_evaluations")
