# SPDX-License-Identifier: MIT
"""Correctness suite for the exact 0/1 knapsack solver in ../main.py.

Derivation (from RULES.txt, read before any solver code):
- A case is usable items (weight <= W); the answer is the maximum total
  value of a subset whose total weight is at most W. Items are 0/1.
- Bounds: 1e-12 cap on weight, values >= 0, W up to 1e18, N=0 and W=0
  allowed, items heavier than W are never usable, zero-value items allowed.
- Every case meets one of: n*W <= 2e6, n*total_value <= 2e6, n <= 30,
  or all usable items fit. The shapes below mirror the hidden suites the
  RULES list (edges, small random, all-fit, sparse-usable, mixed kinds,
  meet-in-the-middle 26/28/30, dense value=weight+800, N=20000 W=60,
  20-case cap DP, grouped-value 500).

Oracles here share no code with the solver: brute-force subset
enumeration for tiny n, a textbook capacity DP with plain while loops,
a textbook value DP, and an independently written Pareto-frontier merge
for the meet-in-the-middle shapes.
"""
import itertools
import os
import random
import subprocess
import sys
import tempfile
import time
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import main as solver


def brute(items, W):
    """Optimum by enumerating every subset. Trustworthy, exponential."""
    best = 0
    usable = [(w, v) for w, v in items if w <= W]
    for r in range(len(usable) + 1):
        for combo in itertools.combinations(usable, r):
            tw = 0
            tv = 0
            for w, v in combo:
                tw += w
                tv += v
            if tw <= W and tv > best:
                best = tv
    return best


def oracle_cap_dp(items, W):
    """Textbook capacity DP, written with explicit index loops."""
    dp = [0] * (W + 1)
    for w, v in items:
        if w > W or v == 0:
            continue
        c = W
        while c >= w:
            cand = dp[c - w] + v
            if cand > dp[c]:
                dp[c] = cand
            c -= 1
    return max(dp)


def oracle_val_dp(items, W):
    """Textbook value DP: cheapest weight per exact value."""
    usable = [(w, v) for w, v in items if w <= W and v > 0]
    total = sum(v for _, v in usable)
    inf = W + 1
    dp = [inf] * (total + 1)
    dp[0] = 0
    for w, v in usable:
        c = total - v
        while c >= 0:
            cand = dp[c] + w
            if cand < dp[c + v]:
                dp[c + v] = cand
            c -= 1
    best = 0
    for c in range(total + 1):
        if dp[c] <= W:
            best = c
    return best


def oracle_frontier(items, W):
    """Pareto frontier built item by item (no subset enumeration)."""
    frontier = [(0, 0)]
    for w, v in items:
        if w > W or v == 0:
            continue
        grown = [(fw + w, fv + v) for fw, fv in frontier if fw + w <= W]
        merged = sorted(frontier + grown)
        keep = []
        best_v = -1
        for mw, mv in merged:
            if mv > best_v:
                keep.append((mw, mv))
                best_v = mv
        frontier = keep
    return frontier[-1][1]


class KnownOptima(unittest.TestCase):
    def test_brief_examples(self):
        self.assertEqual(solver.solve([(5, 10), (4, 40), (6, 30)], 10), 70)
        self.assertEqual(solver.solve([(10, 100)], 5), 0)
        # weights 3+4 = 7 == W exactly, values 5+6 = 11 (RULES correction)
        self.assertEqual(solver.solve([(3, 5), (4, 6)], 7), 11)

    def test_kit_edge_batch(self):
        # The kit's ex3-edges cases transcribed line by line (nesting
        # follows the N on each header line); the expected vector is the
        # kit reference output verbatim.
        cases = [
            ([], 5),
            ([(1, 5), (2, 6)], 0),
            ([(4, 10), (9, 20)], 3),
            ([(8, 13), (9, 50)], 8),
            ([(2, 0), (3, 0), (1, 0)], 6),
            ([(5, 50), (3, 27), (3, 27)], 6),
            ([(3, 4)], 9),
            ([(1000000000000, 1000000000), (999999999999, 999999999),
              (1, 0), (77, 5)], 1000000000000000000),
            ([(1000000000000, 3), (1000000000000, 2), (700000000000, 2),
              (800000000000, 1), (600000000000, 1)], 2500000000000),
        ]
        expected = [0, 0, 0, 13, 0, 54, 4, 2000000004, 6]
        for (items, W), want in zip(cases, expected):
            self.assertEqual(solver.solve(list(items), W), want, (items, W))

    def test_greedy_ratio_loses(self):
        # best value/weight first takes (6,7) and blocks everything else
        self.assertEqual(solver.solve([(6, 7), (5, 5), (5, 5)], 10), 10)

    def test_no_unbounded_reuse(self):
        self.assertEqual(solver.solve([(2, 3)], 4), 3)
        self.assertEqual(solver.solve([(2, 3), (3, 4)], 6), 7)

    def test_empty_and_zero_capacity(self):
        self.assertEqual(solver.solve([], 0), 0)
        self.assertEqual(solver.solve([], 10 ** 18), 0)
        self.assertEqual(solver.solve([(1, 9), (2, 9)], 0), 0)

    def test_all_too_heavy_and_exact_fit(self):
        self.assertEqual(solver.solve([(5, 9), (6, 9)], 4), 0)
        self.assertEqual(solver.solve([(7, 42)], 7), 42)

    def test_zero_values(self):
        self.assertEqual(solver.solve([(1, 0), (2, 0)], 10), 0)

    def test_duplicate_equal_items(self):
        self.assertEqual(solver.solve([(3, 27), (3, 27)], 6), 54)
        self.assertEqual(solver.solve([(3, 27), (3, 27)], 3), 27)


class CrossValidation(unittest.TestCase):
    def test_small_random_vs_bruteforce(self):
        rng = random.Random(20261211)
        for trial in range(300):
            n = rng.randint(0, 13)
            W = rng.randint(0, 40)
            items = [(rng.randint(1, 15), rng.randint(0, 30))
                     for _ in range(n)]
            got = solver.solve(list(items), W)
            want = brute(items, W)
            self.assertEqual(got, want, (trial, items, W))

    def test_capacity_kind_vs_textbook_dp(self):
        rng = random.Random(777)
        for trial in range(40):
            n = rng.randint(40, 90)
            W = rng.randint(200, 500)
            items = [(rng.randint(1, W // 2), rng.randint(0, 1000000))
                     for _ in range(n)]
            got = solver.solve(list(items), W)
            want = oracle_cap_dp(items, W)
            self.assertEqual(got, want, (trial, W))

    def test_values_kind_vs_textbook_dp(self):
        rng = random.Random(31337)
        for trial in range(40):
            n = rng.randint(40, 80)
            items = [(rng.randint(10 ** 8, 10 ** 12), rng.randint(0, 10))
                     for _ in range(n)]
            total_w = sum(w for w, _ in items)
            W = total_w * 3 // 10
            got = solver.solve(list(items), W)
            want = oracle_val_dp(items, W)
            self.assertEqual(got, want, (trial,))

    def test_grouped_values_500(self):
        rng = random.Random(4242)
        items = [(rng.randint(10 ** 9, 10 ** 12), rng.randint(1, 4))
                 for _ in range(500)]
        W = sum(w for w, _ in items) * 3 // 10
        self.assertEqual(solver.solve(list(items), W),
                         oracle_val_dp(items, W))

    def test_mitm_kind_vs_frontier(self):
        rng = random.Random(99)
        for n in (26, 28, 30):
            items = [(rng.randint(10 ** 11, 10 ** 12),
                      rng.randint(10 ** 8, 10 ** 9)) for _ in range(n)]
            total_w = sum(w for w, _ in items)
            for frac in (4, 5):
                W = total_w * frac // 10
                got = solver.solve(list(items), W)
                want = oracle_frontier(items, W)
                self.assertEqual(got, want, (n, frac))

    def test_mitm_equal_ratio(self):
        # values close to weight/1000: ratio ties stress the bound
        rng = random.Random(555)
        items = [(rng.randint(10 ** 11, 10 ** 12),
                  rng.randint(10 ** 11, 10 ** 12) // 1000)
                 for _ in range(30)]
        W = sum(w for w, _ in items) // 2
        self.assertEqual(solver.solve(list(items), W),
                         oracle_frontier(items, W))

    def test_dense_kind_vs_textbook_dp(self):
        rng = random.Random(150150)
        items = [(rng.randint(1, 4000),
                  rng.randint(1, 4000) + 800 + rng.randint(-5, 5))
                 for _ in range(150)]
        items = [(w, w + 800 + rng.randint(-5, 5)) for w, _ in items]
        self.assertEqual(solver.solve(list(items), 8000),
                         oracle_cap_dp(items, 8000))

    def test_sparse_usable_kind(self):
        rng = random.Random(2024)
        usable = [(rng.randint(1, 4000), rng.randint(0, 10 ** 9))
                  for _ in range(250)]
        heavy = [(rng.randint(4001, 10 ** 12), rng.randint(0, 10 ** 9))
                 for _ in range(19750)]
        items = usable + heavy
        rng.shuffle(items)
        self.assertEqual(solver.solve(list(items), 4000),
                         oracle_cap_dp(usable, 4000))

    def test_all_fit_kind(self):
        rng = random.Random(808)
        items = [(rng.randint(1, 10 ** 12), rng.randint(0, 10 ** 9))
                 for _ in range(300)]
        W = sum(w for w, _ in items)
        self.assertEqual(solver.solve(list(items), W),
                         sum(v for _, v in items))
        self.assertEqual(solver.solve(list(items), 10 ** 18),
                         sum(v for _, v in items))

    def test_all_fit_mixed_heavy_kind(self):
        # RULES shape: 10,000 light usable items that all fit plus
        # 5,000 heavier than W; the answer is the usable sum.
        rng = random.Random(909)
        light = [(rng.randint(1, 10 ** 8), rng.randint(0, 10 ** 9))
                 for _ in range(10000)]
        heavy = [(rng.randint(9 * 10 ** 11, 10 ** 12),
                  rng.randint(0, 10 ** 9)) for _ in range(5000)]
        items = light + heavy
        rng.shuffle(items)
        want = sum(v for _, v in light)
        t0 = time.perf_counter()
        got = solver.solve(list(items), 9 * 10 ** 11)
        self.assertLess(time.perf_counter() - t0, 2.0)
        self.assertEqual(got, want)

    def test_small_capacity_many_items(self):
        rng = random.Random(60)
        items = [(rng.randint(1, 60), rng.randint(0, 10 ** 9))
                 for _ in range(20000)]
        self.assertEqual(solver.solve(list(items), 60),
                         oracle_cap_dp(
                             [(w, v) for w, v in items if w <= 60], 60))


class FileIO(unittest.TestCase):
    def run_batch(self, text):
        with tempfile.TemporaryDirectory() as td:
            inp = os.path.join(td, "in")
            outp = os.path.join(td, "out")
            os.makedirs(inp)
            os.makedirs(outp)
            with open(os.path.join(inp, "case-x.in"), "w") as fh:
                fh.write(text)
            env = dict(os.environ)
            env["MAKEFUN_INPUT_DIR"] = inp
            env["MAKEFUN_OUTPUT_DIR"] = outp
            root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            r = subprocess.run(
                [sys.executable, os.path.join(root, "main.py")],
                env=env, capture_output=True, timeout=30)
            self.assertEqual(r.returncode, 0, r.stderr.decode())
            with open(os.path.join(outp, "case-x.out")) as fh:
                return fh.read()

    def test_batch_answers_and_determinism(self):
        text = ("3\n2 7\n3 5\n4 6\n0 5\n3 10\n6 7\n5 5\n5 5\n")
        first = self.run_batch(text)
        second = self.run_batch(text)
        self.assertEqual(first, "11\n0\n10\n")
        self.assertEqual(first, second)


class TimeSmoke(unittest.TestCase):
    """The large RULES shapes must finish well inside their caps locally."""

    def timed_solve(self, items, W, budget=2.0):
        t0 = time.perf_counter()
        ans = solver.solve(list(items), W)
        elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, budget, (len(items), W, elapsed))
        return ans

    def test_large_shapes(self):
        rng = random.Random(20261204)
        cap20 = []
        for _ in range(20):
            n = rng.randint(80, 120)
            W = rng.randint(500, 800)
            cap20.append(([(rng.randint(1, W // 2),
                            rng.randint(0, 10 ** 6)) for _ in range(n)], W))
        for items, W in cap20:
            self.timed_solve(items, W)
        dense = [(w, w + 800 + rng.randint(-5, 5))
                 for w in (rng.randint(1, 4000) for _ in range(150))]
        self.assertEqual(self.timed_solve(dense, 8000),
                         oracle_cap_dp(dense, 8000))
        mitm = [(rng.randint(10 ** 11, 10 ** 12),
                 rng.randint(10 ** 8, 10 ** 9)) for _ in range(30)]
        W = sum(w for w, _ in mitm) // 2
        self.assertEqual(self.timed_solve(mitm, W), oracle_frontier(mitm, W))


if __name__ == "__main__":
    unittest.main(verbosity=2)
