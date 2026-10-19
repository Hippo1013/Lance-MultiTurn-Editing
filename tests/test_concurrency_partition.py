import importlib.util
from pathlib import Path
import unittest
spec=importlib.util.spec_from_file_location('concurrency_benchmark',Path(__file__).resolve().parents[1]/'scripts/benchmark_intervention_concurrency.py')
benchmark=importlib.util.module_from_spec(spec);spec.loader.exec_module(benchmark)
class PartitionTests(unittest.TestCase):
    def test_all_samples_exactly_once(self):
        for concurrency in (1,2,4):
            groups=[benchmark.assigned_cases(list(range(4)),concurrency,s) for s in range(concurrency)]
            self.assertEqual(sorted(x for group in groups for x in group),list(range(4)))
            self.assertEqual({len(g) for g in groups},{4//concurrency})
    def test_invalid_slot(self):
        with self.assertRaises(ValueError):benchmark.assigned_cases([1,2],2,2)
if __name__=='__main__':unittest.main()
