import unittest
from pathlib import Path
from src.benchmark import load_benchmark
from src.metrics import hypervolume,insert_nondominated,normalise,objective_bounds,dispatch_scores

DATA=Path(__file__).resolve().parents[1]/"data"


class MetricsTests(unittest.TestCase):
    def test_single_box(self):
        self.assertAlmostEqual(hypervolume([(0.2,0.5,0.5)],(1,1,1)),0.2)

    def test_overlapping_boxes(self):
        self.assertAlmostEqual(hypervolume([(0.2,0.5,0.5),(0.5,0.2,0.5)],(1,1,1)),0.275)

    def test_duplicates_and_dominated(self):
        p=(0.2,0.3,0.4)
        self.assertAlmostEqual(hypervolume([p,p,(0.4,0.5,0.6)]),hypervolume([p]))
        self.assertEqual(insert_nondominated([p],(0.4,0.5,0.6)),[p])

    def test_common_bounds_and_dispatch(self):
        b=load_benchmark("t0p25_b1p5_m3_n10_r0",DATA)
        bounds=objective_bounds(b)
        for rule in ("FIFO","EDD"):
            point=normalise(dispatch_scores(b,rule),bounds)
            self.assertTrue(all(0<=v<=1 for v in point))
            self.assertGreater(hypervolume([point]),0)


if __name__=="__main__":
    unittest.main()
