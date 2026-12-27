from pathlib import Path
from random import Random
import unittest
from src.benchmark import load_benchmark
from src.chromosome import random_chromosome
from src.hybrid import run_hybrid,run_random_screening,select_screened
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
        self.assertEqual(len(f),111)
        self.assertEqual(len(f),len(e.names))

    def test_selection_quota(self):
        selected=select_screened([(i,100-i,10) for i in range(30)],10,Random(42))
        self.assertEqual(len({i for i,_ in selected}),10)
        self.assertEqual(sum(k=="predicted" for _,k in selected),8)
        self.assertEqual(sum(k=="exploration" for _,k in selected),2)

    def test_warmup_budget_and_predictions(self):
        baseline=run_nsga2(self.benchmark,60,360,42)
        control=run_random_screening(self.benchmark,60,420,42)
        # Only unit tests use fewer trees; the CLI uses 200 per objective.
        h=run_hybrid(self.benchmark,60,420,42,trees=8)
        r=h.run
        self.assertEqual(r.archive[:360],baseline.archive)
        self.assertEqual(control.run.archive[:360],baseline.archive)
        self.assertEqual(len(control.run.archive),420)
        self.assertEqual(control.run.history[-1]["scenario_decodes"],12600)
        self.assertEqual(control.run.history[-1]["mode"],"random_screened")
        self.assertEqual(control.run.history[-1]["random_selected"],60)
        self.assertEqual(control.model_updates,[])
        self.assertEqual(control.features,[])
        self.assertEqual([(x["order"],x["machines"]) for x in h.screening_log],
                         [(x["order"],x["machines"]) for x in control.screening_log])
        self.assertEqual(len(r.archive),420)
        self.assertEqual(r.history[-1]["scenario_decodes"],12600)
        self.assertEqual(r.history[-1]["mode"],"rf_screened")
        self.assertEqual(len(h.screening_log),180)
        self.assertEqual(sum(x["evaluation"] is not None for x in h.screening_log),60)
        self.assertEqual(sum(x["selection"]=="predicted" for x in h.screening_log),48)
        self.assertEqual(sum(x["selection"]=="exploration" for x in h.screening_log),12)
        self.assertEqual(h.model_updates[0]["training_size"],360)
        self.assertEqual(len(h.features),420)
        self.assertEqual(r.history[-1]["prediction_count"],60)
        self.assertEqual(r.history[-1]["exploration_prediction_count"],12)
        from src.experiments import prediction_summary
        report=prediction_summary(h)
        self.assertEqual(report["rf_prediction_count"],60)
        self.assertAlmostEqual(report["rf_mae_tail_weighted_tardiness"],
                               r.history[-1]["mae_tail_weighted_tardiness"])
        self.assertTrue(all(x["actual_tail_weighted_tardiness"] is not None
                            for x in h.screening_log if x["evaluation"] is not None))
        self.assertTrue(all(x["actual_tail_weighted_tardiness"] is None
                            for x in h.screening_log if x["evaluation"] is None))
        for i in r.pareto:
            self.assertFalse(any(dominates(j.objectives,i.objectives) for j in r.archive))


if __name__=="__main__":
    unittest.main()
