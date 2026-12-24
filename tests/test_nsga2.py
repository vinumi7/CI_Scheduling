from pathlib import Path
import random
import unittest

from src.benchmark import load_benchmark
from src.chromosome import Chromosome, breed, random_chromosome
from src.nsga2 import dominates, rank_and_crowd, run_nsga2

DATA = Path(__file__).resolve().parents[1] / "data"


class NSGA2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.benchmark = load_benchmark("t0p25_b1p5_m3_n10_r0", DATA)
        cls.instance = cls.benchmark.scenarios[0][1]

    def test_dominance_and_fronts(self):
        scores = [(1, 3, 1), (3, 1, 1), (4, 4, 2), (1, 3, 1)]
        fronts, ranks, crowd = rank_and_crowd(scores)
        self.assertEqual(set(fronts[0]), {0, 1, 3})
        self.assertEqual(fronts[1], [2])
        self.assertEqual(ranks, [0, 0, 1, 0])
        self.assertFalse(dominates(scores[0], scores[3]))

    def test_genetic_operators(self):
        rng = random.Random(42)
        a = random_chromosome(self.instance, rng)
        b = random_chromosome(self.instance, rng)
        expected = {j.job_id for j in self.instance.jobs}
        for _ in range(100):
            c = breed(a, b, self.instance, rng)
            self.assertEqual(set(c.order), expected)
            self.assertEqual(len(c.order), len(expected))
            self.assertEqual(len(c.machines), len(expected))
            for j, m in zip(self.instance.jobs, c.machines):
                self.assertIn(m, j.processing)
            a, b = b, c

    def test_equivalent_queue_signatures(self):
        order = tuple(j.job_id for j in self.instance.jobs)
        assignments = ("M1", "M2") + ("M3",) * (len(order) - 2)
        a = Chromosome(order, assignments)
        b = Chromosome((order[1], order[0], *order[2:]), assignments)
        self.assertEqual(a.signature(self.instance), b.signature(self.instance))

    def test_budget_uniqueness_and_reproducibility(self):
        a = run_nsga2(self.benchmark, population_size=10, budget=35, seed=42)
        b = run_nsga2(self.benchmark, population_size=10, budget=35, seed=42)
        self.assertEqual(len(a.archive), 35)
        self.assertEqual(a.history[-1]["scenario_decodes"], 245)
        self.assertEqual(len(a.population), 10)
        self.assertEqual(len({p.chromosome.signature(self.instance) for p in a.archive}), 35)
        self.assertEqual(a.archive, b.archive)
        self.assertEqual(a.stats.attempted, a.stats.duplicates + 35)
        for p in a.pareto:
            self.assertFalse(any(dominates(q.objectives, p.objectives) for q in a.archive))


if __name__ == "__main__":
    unittest.main()
