from pathlib import Path
from random import Random
import unittest
from src.benchmark import load_benchmark
from src.chromosome import random_chromosome
from src.hybrid import run_hybrid,select_screened
from src.nsga2 import run_nsga2,dominates
from src.rf_surrogate import FeatureExtractor

DATA=Path(__file__).resolve().parents[1]/"data"


class HybridTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.benchmark=load_benchmark("t0p25_b1p5_m3_n10_r0",DATA)

    def test_features(self):
        e=FeatureExtractor(self.benchmark)
        f=e.transform(random_chromosome(e.instance,Random(42)))
        self.assertEqual(len(f),81)
        self.assertEqual(len(f),len(e.names))

    def test_selection_quota(self):
        selected=select_screened([(i,100-i,10) for i in range(30)],10,Random(42))
        self.assertEqual(len({i for i,_ in selected}),10)
        self.assertEqual(sum(k=="predicted" for _,k in selected),8)
        self.assertEqual(sum(k=="exploration" for _,k in selected),2)

    def test_warmup_budget_and_predictions(self):
        baseline=run_nsga2(self.benchmark,60,360,42)
        # Only unit tests use fewer trees; the CLI uses 200 per objective.
        h=run_hybrid(self.benchmark,60,420,42,trees=8)
        r=h.run
        self.assertEqual(r.archive[:360],baseline.archive)
        self.assertEqual(len(r.archive),420)
        self.assertEqual(r.history[-1]["scenario_decodes"],2940)
        self.assertEqual(r.history[-1]["mode"],"screened")
        self.assertEqual(len(h.screening_log),180)
        self.assertEqual(sum(x["evaluation"] is not None for x in h.screening_log),60)
        self.assertEqual(sum(x["selection"]=="predicted" for x in h.screening_log),48)
        self.assertEqual(sum(x["selection"]=="exploration" for x in h.screening_log),12)
        self.assertEqual(h.model_updates[0]["training_size"],360)
        self.assertEqual(len(h.features),420)
        for i in r.pareto:
            self.assertFalse(any(dominates(j.objectives,i.objectives) for j in r.archive))


if __name__=="__main__":
    unittest.main()
