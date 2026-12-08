"""Verify native coverage, dependencies, and numerical equivalence for Experiment 004."""

from collections import Counter, defaultdict
from dataclasses import replace
from itertools import product
from math import sqrt
from pathlib import Path
import unittest

from compile.opt.attention_dataflow import Dataflow, instantiate
from native_helpers import expand_arch
from parser import ast as A, parse, serialize

try:
    import numpy as np
except ImportError:
    np = None


FRONTEND = Path(__file__).resolve().parents[1]
LIB = FRONTEND / "lib"
PROG = FRONTEND / "asm/qwen3/experiments/attention_dataflow.progir"
ALGO = LIB / "qwen_decode_attention.algoir"


def workload(candidate):
    model = dict(B=2, HQ=10, HKV=2, D=24, CONTEXTS=[70, 82], NUM_SMS=132)
    return model, instantiate(PROG, ALGO, LIB, model, candidate)[1:]


def phase_name(name):
    return name.split("_", 1)[0]


def native_accesses(arch):
    tensors, _, ops = expand_arch(arch)
    names = {t.id: t.name for t in tensors}
    accesses = defaultdict(lambda: defaultdict(list))
    for op in ops:
        if op.opcode in (A.NativeOpcode.TMA_LOAD.value, A.NativeOpcode.TMA_STORE.value):
            accesses[phase_name(op.name), op.cta][names[op.tensor], op.opcode].append(op)
    return ops, accesses


LOAD = A.NativeOpcode.TMA_LOAD.value
STORE = A.NativeOpcode.TMA_STORE.value


class AttentionGraphTests(unittest.TestCase):
    def test_native_transformation_coverage(self):
        for scores, splits, order in product(("register", "HBM"), (1, 3), ("head", "split")):
            with self.subTest(scores=scores, splits=splits, order=order):
                config = Dataflow(heads=3, splits=splits, tile=16, scores=scores, cta_order=order)
                model, (flow, arch) = workload(config)
                parse(serialize(flow))
                parse(serialize(arch))
                _, accesses = native_accesses(arch)
                first = "online" if scores == "register" else "qk"
                second = "online" if scores == "register" else "av"
                final = "merge" if splits > 1 else second
                self.assertEqual([r.symbol for r in arch.regions],
                                 (["online"] if scores == "register" else ["qk", "av"])
                                 + (["merge"] if splits > 1 else []))
                covered = Counter()
                final_rows = Counter()
                for (phase, cta), records in accesses.items():
                    if phase == final:
                        for op in records["O", STORE]:
                            final_rows.update(range(op.tile[0], op.tile[0] + op.tile[2]))
                    if phase != first:
                        continue
                    (query,) = records["Q", LOAD]
                    row, _, heads, _ = query.tile
                    for k, v in zip(records["K", LOAD], accesses[second, cta]["V", LOAD], strict=True):
                        self.assertEqual(k.tile, v.tile)
                        for head in range(row, row + heads):
                            covered.update((head, token) for token in
                                           range(k.tile[0], k.tile[0] + k.tile[2]))
                    if scores == "HBM":
                        rng = [op.tile for op in records["Scores", STORE]]
                        self.assertEqual(rng, [op.tile for op in accesses["av", cta]["Scores", LOAD]])
                        self.assertTrue(all(box[0] == row and box[2] == heads for box in rng))
                length_prefix = 0
                expected = Counter()
                group = model["HQ"] // model["HKV"]
                for b, context in enumerate(model["CONTEXTS"]):
                    length = context + 1
                    for head in range(model["HQ"]):
                        key = length_prefix * model["HKV"] + head // group * length
                        expected.update((b * model["HQ"] + head, key + token)
                                        for token in range(length))
                    length_prefix += length
                self.assertEqual(covered, expected)
                self.assertEqual(final_rows, Counter(range(model["B"] * model["HQ"])))

    def test_v_trigger_and_independent_slot_lifetimes(self):
        for trigger in ("independent", "producer_issue", "probability"):
            config = Dataflow(heads=3, splits=1, tile=16, v_after=trigger, k_slots=1, v_slots=2)
            _, (_, arch) = workload(config)
            ops, accesses = native_accesses(arch)
            by_id = {node.id: node for node in ops}

            def selected(ids, name, k):
                return [node for i in ids for node in (by_id[i],)
                        if name in node.name and node.pipeline_iteration == k]

            for records in accesses.values():
                for i, (key, value) in enumerate(zip(records["K", LOAD], records["V", LOAD], strict=True)):
                    if i >= 1:
                        self.assertTrue(selected(key.after_complete, "_qk_", i - 1))
                    if i >= 2:
                        self.assertTrue(selected(value.after_complete, "_pv_", i - 2))
                    self.assertEqual(bool(selected(value.after_issue, "_qk_", i)),
                                     trigger == "producer_issue")
                    self.assertEqual(bool(selected(value.after_complete, "_prob_cast_", i)),
                                     trigger == "probability")


def bf16(values):
    raw = np.ascontiguousarray(values, dtype=np.float32).view(np.uint32)
    return ((raw + 0x7fff + ((raw >> 16) & 1)) & 0xffff0000).view(np.float32)


@unittest.skipIf(np is None, "NumPy is required for attention numeric regression")
class AttentionMathTests(unittest.TestCase):
    def test_native_partitions_against_dense_reference(self):
        rng = np.random.default_rng(235)
        output = {}
        dimensions = None
        for scores, splits, order, trigger in product(
                ("register", "HBM"), (1, 3), ("head", "split"), ("independent", "probability")):
            case = Dataflow(heads=3, splits=splits, tile=16, scores=scores, cta_order=order, v_after=trigger)
            model, (_, arch) = workload(case)
            if dimensions is None:
                d = model["D"]
                q = bf16(rng.normal(size=(model["B"] * model["HQ"], d)))
                n = sum(c + 1 for c in model["CONTEXTS"]) * model["HKV"]
                k = bf16(rng.normal(size=(n, d)))
                v = bf16(rng.normal(size=(n, d)))
                dense = []
                per_request = 0
                for b, context in enumerate(model["CONTEXTS"]):
                    length = context + 1
                    for head in range(model["HQ"]):
                        a = per_request + head // (model["HQ"] // model["HKV"]) * length
                        logits = q[b * model["HQ"] + head] @ k[a:a + length].T / sqrt(d)
                        p = np.exp(logits - logits.max())
                        dense.append((p / p.sum()) @ v[a:a + length])
                    per_request += model["HKV"] * length
                dense = np.stack(dense)
                dimensions = d
            _, accesses = native_accesses(arch)
            reference = self.replay(accesses, case, q, k, v)
            np.testing.assert_allclose(reference, dense, rtol=.025, atol=.004)
            for row in (reference, dense):
                self.assertTrue(np.isfinite(row).all())
            key = splits
            if key not in output:
                output[key] = reference
            np.testing.assert_allclose(reference, output[key], rtol=0, atol=1e-6)

    def replay(self, accesses, case, q, k, v):
        first = "online" if case.scores == "register" else "qk"
        second = "online" if case.scores == "register" else "av"
        partials = defaultdict(list)
        for (phase, cta), records in accesses.items():
            if phase != first:
                continue
            (query,) = records["Q", LOAD]
            row, _, heads, dim = query.tile
            qb = q[row:row + heads]
            maximum = np.full(heads, -np.inf, np.float32)
            ell = np.zeros(heads, np.float32)
            accum = np.zeros((heads, dim), np.float32)
            v_loads = accesses[second, cta]["V", LOAD]
            materialized = {}
            if case.scores == "HBM":
                for ko, score_store in zip(records["K", LOAD], records["Scores", STORE], strict=True):
                    b, _, count, _ = ko.tile
                    materialized[score_store.tile] = qb @ k[b:b + count].T / sqrt(dim)
                score_loads = accesses[second, cta]["Scores", LOAD]
                logits = (materialized[op.tile] for op in score_loads)
            else:
                logits = (qb @ k[op.tile[0]:op.tile[0] + op.tile[2]].T / sqrt(dim)
                          for op in records["K", LOAD])
            for block, value in zip(logits, v_loads, strict=True):
                v0, _, length, _ = value.tile
                new_max = np.maximum(maximum, block.max(axis=1))
                alpha = np.exp(maximum - new_max)
                p = np.exp(block - new_max[:, None])
                ell = ell * alpha + p.sum(axis=1)
                accum = accum * alpha[:, None] + bf16(p) @ v[v0:v0 + length]
                maximum = new_max
            for h in range(heads):
                partials[row + h].append((maximum[h] + np.log(ell[h]), accum[h] / ell[h]))
        rows = []
        for h in range(q.shape[0]):
            lse = np.array([pair[0] for pair in partials[h]])
            weights = np.exp(lse - lse.max())
            combine = weights @ np.stack([pair[1] for pair in partials[h]]) / weights.sum()
            rows.append(bf16(combine))
        return np.stack(rows)


if __name__ == "__main__":
    unittest.main()
