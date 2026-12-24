import unittest
from pathlib import Path
from src.data import load_instance, merge_intervals
from src.scheduler import earliest_start, decode
from src.objectives import evaluate


class StarterTests(unittest.TestCase):
    def setUp(self):
        self.instance = load_instance(Path(__file__).resolve().parents[1] / "data/sample")
        self.order = [j.job_id for j in self.instance.jobs]
        self.assignment = {j.job_id: min(j.processing, key=j.processing.get)
                           for j in self.instance.jobs}

    def test_downtime_example(self):
        self.assertEqual(earliest_start(8, 4, [(10, 13)]), 13)

    def test_boundary_contact(self):
        self.assertEqual(earliest_start(6, 4, [(10, 13)]), 6)
        self.assertEqual(earliest_start(13, 4, [(10, 13)]), 13)

    def test_merge(self):
        self.assertEqual(merge_intervals([(5, 10), (2, 5), (8, 12)]), ((2, 12),))

    def test_demo_feasible(self):
        schedule = decode(self.instance, self.order, self.assignment)
        self.assertEqual(len(schedule), 10)
        jobs = {j.job_id: j for j in self.instance.jobs}
        for j in schedule:
            self.assertGreaterEqual(j.start, jobs[j.job_id].release)
            self.assertAlmostEqual(j.end - j.start, jobs[j.job_id].processing[j.machine])
            for start, end in self.instance.downtime[j.machine]:
                self.assertTrue(j.end <= start or j.start >= end)
        for machine in self.instance.downtime:
            queue = sorted((j for j in schedule if j.machine == machine), key=lambda j: j.start)
            for a, b in zip(queue, queue[1:]):
                self.assertLessEqual(a.end, b.start)
        self.assertTrue(all(value >= 0 for value in evaluate(schedule)))

    def test_duplicate_job(self):
        with self.assertRaises(ValueError):
            decode(self.instance, self.order[:-1] + [self.order[0]], self.assignment)

    def test_invalid_machine(self):
        self.assignment[self.order[0]] = "M4"
        with self.assertRaises(ValueError):
            decode(self.instance, self.order, self.assignment)


if __name__ == "__main__":
    unittest.main()
