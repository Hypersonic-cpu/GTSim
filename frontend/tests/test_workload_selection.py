import unittest

from workload.selection import SelectionHistory, SelectionQuery, SyntheticSelection
from workload.selection import selection_digest, uniform_ids


class SelectionTests(unittest.TestCase):
    def sample(self, layer, **kwargs):
        return uniform_ids(42, "attention", 0, 0, layer, 0, 0, 32, 12, **kwargs)

    def test_repeatable_causal_unique_selection(self):
        ids = self.sample(0)
        self.assertEqual(ids, self.sample(0))
        self.assertEqual(sorted(set(ids)), ids)
        self.assertTrue(all(0 <= value < 32 for value in ids))
        self.assertEqual(selection_digest([ids]), selection_digest([self.sample(0)]))

    def test_exact_overlap_and_infeasible_requests(self):
        previous = self.sample(0)
        ids = self.sample(1, previous=previous, overlap=6)
        self.assertEqual(len(set(ids) & set(previous)), 6)
        self.assertEqual(ids, self.sample(1, previous=previous, overlap=6))
        with self.assertRaisesRegex(ValueError, "not enough new IDs"):
            self.sample(1, previous=range(32), overlap=0)

    def test_skew_and_retention_across_layers_and_steps(self):
        for distribution in ("zipf", "hot_cold"):

            def generate():
                provider = SyntheticSelection(
                    seed=24,
                    distribution=distribution,
                    exponent=1.5,
                    hot_fraction=0.25,
                    hot_probability=0.9,
                    layer_retention=1.0,
                    step_retention=1.0,
                )
                sample = SelectionHistory({"attention": provider})
                for step in range(2):
                    for layer in range(2):
                        sample.select(
                            SelectionQuery(
                                "attention", 0, step, layer, 0, 0, 64 + step, 8
                            )
                        )
                return sample.records

            records = generate()
            self.assertEqual(records, generate())
            self.assertTrue(all(record[-1] == records[0][-1] for record in records))
            self.assertGreater(sum(token < 16 for token in records[0][-1]), 4)
