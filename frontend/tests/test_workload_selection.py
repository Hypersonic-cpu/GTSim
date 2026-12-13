import unittest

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
