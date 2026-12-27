"""Tests on development instances only; no stress or final evaluation access."""
import csv
from dataclasses import replace
from pathlib import Path
from statistics import mean
import unittest

from src.benchmark import load_benchmark, load_unseen_benchmark, Benchmark
from src.data import Instance, Job
from src.fitness import demo_policy, evaluate_policy, evaluate_frozen_policy, validate_schedule
from src.scheduler import decode
from src.objectives import evaluate, aggregate_objectives
from src.metrics import objective_bounds, normalise
from src.chromosome import random_chromosome
from random import Random
import json
import shutil
import tempfile

DATA = Path(__file__).resolve().parents[1] / "data"
DEMO = "t0p25_b1p5_m3_n10_r0"


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.benchmark = load_benchmark(DEMO, DATA)
        self.instance = self.benchmark.nominal
        self.order, self.assignment = demo_policy(self.instance)

    def test_dimensions(self):
        self.assertEqual(self.benchmark.split, "development")
        self.assertEqual(len(self.instance.jobs), 10)
        self.assertEqual(len(self.instance.downtime), 3)
        self.assertEqual(len(self.benchmark.scenarios), 30)

    def test_analytic_objectives(self):
        j = Job("J01", 8.0, 15.0, 2.0, {"M1": 4.0})
        instance = Instance((j,), {"M1": ((10.0, 13.0),), "M2": (), "M3": ()})
        schedule = decode(instance, ["J01"], {"J01": "M1"})
        validate_schedule(instance, schedule, ["J01"], {"J01": "M1"})
        self.assertEqual(evaluate(schedule), (17.0, 4.0))

    def test_mean_and_tail(self):
        r = evaluate_policy(self.benchmark, self.order, self.assignment)
        self.assertEqual(len(r.scenarios), 30)
        for i in range(2):
            self.assertAlmostEqual(r.objectives[i], mean(s.objectives[i] for s in r.scenarios))
        worst = sorted(r.scenarios, key=lambda s: (-s.objectives[1], s.scenario_id))[:3]
        self.assertAlmostEqual(r.objectives[2], mean(s.objectives[1] for s in worst))
        self.assertEqual(r.tail_scenario_ids, tuple(s.scenario_id for s in worst))

    def test_hand_calculated_tail(self):
        scores = [(2*i, i) for i in range(1, 31)]
        self.assertEqual(aggregate_objectives(scores), (31, 15.5, 29))
        self.assertEqual(aggregate_objectives([(i, i) for i in range(1, 91)]),
                         (45.5, 45.5, 86))
        with self.assertRaises(ValueError):
            aggregate_objectives(scores[:-1])

    def test_synthetic_90_scenario_final_fitness_guard(self):
        nominal = Instance((Job("J01", 0., 0., 1., {"M1": 1.}),),
                           {"M1": (), "M2": (), "M3": ()})
        cases = tuple((f"synthetic_{i}", Instance(
            (Job("J01", 0., 0., 1., {"M1": float(i)}),), nominal.downtime))
            for i in range(1, 91))
        fake = Benchmark("synthetic-test", "evaluation", cases, nominal, "stress")
        result = evaluate_frozen_policy(fake, ["J01"], {"J01": "M1"})
        self.assertEqual(result.objectives, (45.5, 45.5, 86))
        self.assertEqual(len(result.tail_scenario_ids), 9)
        with self.assertRaises(ValueError):
            evaluate_policy(fake, ["J01"], {"J01": "M1"})
        with self.assertRaises(ValueError):
            evaluate_frozen_policy(self.benchmark, self.order, self.assignment)
        with self.assertRaises(ValueError):
            load_unseen_benchmark(DEMO, DATA)

    def test_scenario_processing_applied(self):
        records = json.loads((DATA / "scenarios" / "search" / f"{DEMO}.json").read_text())
        baseline = {j.job_id:j for j in self.instance.jobs}
        for record, (ident, case) in zip(records["scenarios"], self.benchmark.scenarios):
            self.assertEqual(ident, record["scenario_id"])
            for job in case.jobs:
                orig = baseline[job.job_id]
                self.assertEqual((job.release, job.due, job.weight), (orig.release, orig.due, orig.weight))
                for m, p in job.processing.items():
                    f = record["processing_time_factors"][job.job_id][m]
                    self.assertTrue(0.85 <= f <= 1.15)
                    self.assertAlmostEqual(p, orig.processing[m]*f)

    def test_loader_rejects_bad_factor_and_hash(self):
        with tempfile.TemporaryDirectory() as folder:
            dst = Path(folder)
            source = dst/"processed"/"instances"/f"{DEMO}.json"
            search = dst/"scenarios"/"search"/f"{DEMO}.json"
            for f in (source, search):
                f.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(DATA/f.relative_to(dst), f)
            raw = json.loads(search.read_text())
            raw["scenarios"][0]["processing_time_factors"]["J01"]["M1"] = 1.16
            search.write_text(json.dumps(raw))
            with self.assertRaises(ValueError):
                load_benchmark(DEMO, dst)
            shutil.copyfile(DATA/search.relative_to(dst), search)
            raw = json.loads(search.read_text())
            raw["source_sha256"] = "invalid"
            search.write_text(json.dumps(raw))
            with self.assertRaises(ValueError):
                load_benchmark(DEMO, dst)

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
                order, assignment = demo_policy(benchmark.nominal)
                r = evaluate_policy(benchmark, order, assignment)
                self.assertEqual(len(r.scenarios), 30)
                self.assertTrue(all(v >= 0 for v in r.objectives))
                self.assertGreaterEqual(r.objectives[2]+1e-8, r.objectives[1])
                bounds=objective_bounds(benchmark)
                rng=Random(123)
                for _ in range(5):
                    c=random_chromosome(benchmark.nominal,rng)
                    scores=evaluate_policy(benchmark,c.order,c.assignment(benchmark.nominal)).objectives
                    self.assertTrue(all(0<=v<=1+1e-8 for v in normalise(scores,bounds)))


if __name__ == "__main__":
    unittest.main()
