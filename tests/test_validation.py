"""Tests for validation-only protocol, selection and freeze safeguards."""
import unittest
from pathlib import Path
from itertools import product
from run_validation import build_plan,stage_a_configs,stage_b_configs,make_tasks,rank_a,rank_b,freeze

DATA=Path(__file__).resolve().parents[1]/"data"


class ValidationTests(unittest.TestCase):
    def test_full_plan_counts_and_disjoint_ids(self):
        p=build_plan(DATA)
        self.assertEqual(p["planned_stage_a_runs"],126)
        self.assertEqual(p["planned_stage_b_runs"],84)
        self.assertEqual(p["evaluation_budget"],2000)
        self.assertEqual(len(p["validation_instances"]),7)
        self.assertEqual(len(p["evaluation_instances"]),7)
        self.assertFalse(set(p["validation_instances"]) & set(p["evaluation_instances"]))
        self.assertFalse(set(p["validation_seeds"]) & set(p["final_seeds"]))
        a=list(make_tasks(p,stage_a_configs(p),"stage_a"))
        b=list(make_tasks(p,stage_b_configs(p,{"population_size":50,"mutation_rate":0.1}),"stage_b"))
        self.assertEqual(len(a),126)
        self.assertEqual(len(b),84)
        self.assertTrue(all(r["instance"] in p["validation_instances"] for r in a+b))
        self.assertTrue(all("scenarios/search/" in k or "processed/instances/" in k
                            for k in p["validation_input_sha256"]))

    def test_rank_a_complete_and_deterministic(self):
        p=build_plan(DATA,True)
        rows=[{**t,"hypervolume":0.75,"runtime_seconds":2.0}
              for t in make_tasks(p,stage_a_configs(p),"stage_a")]
        self.assertEqual(rank_a(rows,p)[0]["population_size"],50)
        rows[-1]["hypervolume"]=0.76
        self.assertEqual(rank_a(rows,p)[0]["population_size"],60)
        with self.assertRaises(ValueError):
            rank_a(rows[:-1],p)

    def test_rank_b_matches_both_screeners(self):
        p=build_plan(DATA,True)
        rows=[]
        for t in make_tasks(p,stage_b_configs(p,{"population_size":50,"mutation_rate":0.1}),"stage_b"):
            score=0.7 if t["pool_multiplier"]==2 else 0.8
            rows.append({**t,"hypervolume":score,"runtime_seconds":2})
        self.assertEqual(rank_b(rows,p)[0]["pool_multiplier"],3)
        with self.assertRaises(ValueError):
            rank_b(rows[:-1],p)

    def test_smoke_cannot_freeze(self):
        p=build_plan(DATA,True)
        with self.assertRaises(ValueError):
            freeze(p,{}, {},Path("."))


if __name__=="__main__":
    unittest.main()
