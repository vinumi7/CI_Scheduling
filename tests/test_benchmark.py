"""Tests on development instances only; no stress or final evaluation access."""
import csv
from dataclasses import replace
from pathlib import Path
from statistics import mean
import unittest

from src.benchmark import load_benchmark
from src.data import Instance, Job
from src.fitness import demo_policy, evaluate_policy, validate_schedule
from src.scheduler import decode
from src.objectives import evaluate

DATA = Path(__file__).resolve().parents[1] / "data"
DEMO = "t0p25_b1p5_m3_n10_r0"


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.benchmark = load_benchmark(DEMO, DATA)
        self.instance = self.benchmark.scenarios[0][1]
        self.order, self.assignment = demo_policy(self.instance)

    def test_dimensions(self):
        self.assertEqual(self.benchmark.split, "development")
        self.assertEqual(len(self.instance.jobs), 10)
        self.assertEqual(len(self.instance.downtime), 3)
        self.assertEqual(len(self.benchmark.scenarios), 7)

    def test_analytic_objectives(self):
        j = Job("J01", 8.0, 15.0, 2.0, {"M1": 4.0})
        instance = Instance((j,), {"M1": ((10.0, 13.0),), "M2": (), "M3": ()})
        schedule = decode(instance, ["J01"], {"J01": "M1"})
        validate_schedule(instance, schedule, ["J01"], {"J01": "M1"})
        self.assertEqual(evaluate(schedule), (17.0, 4.0, 5.0))

    def test_mean_and_worst(self):
        r = evaluate_policy(self.benchmark, self.order, self.assignment)
        self.assertEqual(len(r.scenarios), 7)
        for i in range(3):
            self.assertAlmostEqual(r.mean_objectives[i], mean(s.objectives[i] for s in r.scenarios))
            self.assertEqual(r.worst_objectives[i], max(s.objectives[i] for s in r.scenarios))

    def test_validator_rejects_corruption(self):
        schedule = decode(self.instance, self.order, self.assignment)
        with self.assertRaises(ValueError):
            validate_schedule(self.instance, schedule[:-1], self.order, self.assignment)
        bad = [replace(schedule[0], start=-1.0), *schedule[1:]]
        with self.assertRaises(ValueError):
            validate_schedule(self.instance, bad, self.order, self.assignment)

    def test_all_ten_job_development_instances(self):
        with (DATA / "processed" / "manifest.csv").open(newline="", encoding="utf-8") as f:
            ids = [r["instance_id"] for r in csv.DictReader(f)
                   if r["split"] == "development" and int(r["num_jobs"]) == 10]
        self.assertEqual(len(ids), 22)
        for ident in ids:
            with self.subTest(instance=ident):
                benchmark = load_benchmark(ident, DATA)
                order, assignment = demo_policy(benchmark.scenarios[0][1])
                r = evaluate_policy(benchmark, order, assignment)
                self.assertEqual(len(r.scenarios), 7)
                self.assertTrue(all(v >= 0 for v in r.mean_objectives))


if __name__ == "__main__":
    unittest.main()
