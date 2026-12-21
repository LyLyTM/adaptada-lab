import math
import random
import unittest
from fractions import Fraction as F
from itertools import product

from adaptada_lab.core import (
    Cascade, Ladder, NaiveLeaderboard, compositions, empirical_risk,
    energy, exact_run, gram_matrix, grid_size, is_psd_exact,
    leaderboard_error, mc_run, min_n_nontrivial, multinomial_weight,
    paper_b, paper_h, paper_lambda, population_risk, probe_losses,
    reference_representative, run_probe_analyst, run_repeat_analyst,
    theorem21_bound, transcript_bound, trivial_regime, uniform_probs,
    update_budgets,
)


class TestPopulation(unittest.TestCase):
    def test_composition_weights_sum_to_one(self):
        probs = uniform_probs(4)
        total = sum(multinomial_weight(c, probs)
                    for c in compositions(3, 4))
        self.assertEqual(total, F(1))

    def test_empirical_and_population_risk(self):
        u = (F(0), F(1, 2), F(1))
        self.assertEqual(empirical_risk((2, 1, 1), u), F(3, 8))
        self.assertEqual(population_risk(u, uniform_probs(3)), F(1, 2))

    def test_leaderboard_error_definition(self):
        probs = uniform_probs(2)
        models = [(F(1), F(1)), (F(0), F(1))]
        # best pop risk: 1 then 1/2; scores 1, 1/4 -> error 1/4
        self.assertEqual(
            leaderboard_error(models, [F(1), F(1, 4)], probs), F(1, 4))


class TestMechanisms(unittest.TestCase):
    def test_naive_publishes_min_empirical(self):
        mech = NaiveLeaderboard((3, 1))
        self.assertEqual(mech.submit((F(1), F(0))), F(3, 4))
        self.assertEqual(mech.submit((F(1), F(1))), F(3, 4))
        self.assertEqual(mech.submit((F(0), F(1))), F(1, 4))

    def test_ladder_margin(self):
        mech = Ladder((1, 1), F(1, 4))
        self.assertEqual(mech.submit((F(1), F(1))), F(1))  # no gain
        self.assertEqual(mech.submit((F(1), F(0))), F(1, 2))
        # improvement 1/8 < lam: not published
        self.assertEqual(mech.submit((F(3, 8), F(3, 8))), F(1, 2))
        self.assertEqual(mech.changes, 1)

    def test_ladder_changes_at_most_one_over_lambda(self):
        rng = random.Random(0)
        lam = F(1, 8)
        mech = Ladder((5, 5, 5, 5), lam)
        for _ in range(200):
            u = tuple(F(rng.randrange(9), 8) for _ in range(4))
            mech.submit(u)
        self.assertLessEqual(mech.changes, 8)
        self.assertEqual(mech.scores, sorted(mech.scores, reverse=True))

    def test_cascade_quantize_grid(self):
        casc = Cascade([(1, 1)] * 3, F(1, 8))
        for x in (F(0), F(1, 3), F(1), F(2), F(-1)):
            q = casc.quantize(x)
            self.assertTrue(F(0) <= q <= F(1))
            self.assertEqual((q / (F(1, 64))).denominator, 1)
        self.assertEqual(casc.quantize(F(1, 3)), F(21, 64))

    def test_kernel_bounds_and_symmetry(self):
        casc = Cascade([(2, 1, 1), (1, 1, 2), (1, 2, 1)], F(1, 8))
        u, v = (F(1), F(0), F(1, 2)), (F(1, 2), F(1), F(0))
        self.assertEqual(casc.kernel_value(u, v),
                         casc.kernel_value(v, u))
        self.assertTrue(F(0) <= casc.kernel_value(u, u) <= F(1))

    def test_correction_moves_prediction_at_most_half_lambda(self):
        lam = F(1, 4)
        casc = Cascade([(4, 0), (0, 4), (4, 0)], lam)
        u = (F(1), F(0))
        before = casc.prediction(1, u)
        casc.submit(u)  # residual = 1 - 0 > lam: correction
        after = casc.prediction(1, u)
        self.assertEqual(casc.correction_counts(), (1,))
        self.assertLessEqual(abs(after - before), lam / 2)

    def test_candidate_telescopes_to_top_block(self):
        # |candidate - Rhat_h(u)| <= (h-1) lam + lam/8 deterministically
        rng = random.Random(1)
        for h in (2, 3):
            lam = F(1, 8)
            blocks = []
            for _ in range(h + 1):
                counts = [0] * 4
                for _ in range(6):
                    counts[rng.randrange(4)] += 1
                blocks.append(tuple(counts))
            casc = Cascade(blocks, lam)
            for _ in range(30):
                u = tuple(F(rng.randrange(5), 4) for _ in range(4))
                casc.submit(u)
                top = empirical_risk(blocks[h], u)
                self.assertLessEqual(
                    abs(casc.candidates[-1] - top),
                    (h - 1) * lam + lam / 8)


class TestAnalysts(unittest.TestCase):
    def test_probe_analyst_exploits_underrepresented_type(self):
        # type 3 absent from pooled sample: exploit must include it
        d = 4
        probs = uniform_probs(d)
        mech = NaiveLeaderboard((4, 4, 4, 0))
        res = run_probe_analyst(mech, d, probs)
        self.assertIn(3, res["chosen"])
        self.assertGreater(res["lberr"], F(0))

    def test_nonadaptive_final_set_fixed(self):
        d = 4
        probs = uniform_probs(d)
        for counts in ((4, 4, 4, 0), (0, 4, 4, 4), (3, 3, 3, 3)):
            res = run_probe_analyst(NaiveLeaderboard(counts), d, probs,
                                    adaptive=False)
            self.assertEqual(res["chosen"], [0, 1])

    def test_repeat_analyst_kernel_reduces_corrections(self):
        # one persistent block disagreement, near-duplicate probes
        d, lam = 4, F(1, 8)
        blocks = [(2, 2, 2, 2), (8, 0, 0, 0), (0, 3, 3, 2)]
        probs = uniform_probs(d)
        with_k = Cascade(blocks, lam)
        run_repeat_analyst(with_k, d, probs, rounds=16)
        without = Cascade(blocks, lam, kernel=False)
        run_repeat_analyst(without, d, probs, rounds=16)
        self.assertLess(sum(with_k.correction_counts()),
                        sum(without.correction_counts()))


class TestExactEnumeration(unittest.TestCase):
    def test_exact_run_weight_and_ordering(self):
        r = exact_run(d=4, b=2, h=2, lam=F(1, 8),
                      mechanisms=("naive", "ladder", "cascade"))
        self.assertEqual(r["extra"]["weight"], F(1))
        # at b=2 the cascade's block fragmentation hurts (documented)
        self.assertGreater(r["mechanisms"]["cascade"]["lberr"],
                           r["mechanisms"]["naive"]["lberr"])
        self.assertEqual(r["extra"]["lemma41_violations"], F(0))

    def test_lemma41_conditional_bound_exact(self):
        # whenever top block is lam-accurate, lberr <= (h+1) lam
        r = exact_run(d=4, b=3, h=2, lam=F(1, 4),
                      mechanisms=("cascade",))
        self.assertEqual(r["extra"]["lemma41_violations"], F(0))
        self.assertGreater(r["extra"]["top_accurate"], F(0))


class TestEnergy(unittest.TestCase):
    def test_energy_mistake_bound_on_corrections(self):
        # Lemma 5.1: E_i(U) > c lam^2 / 4 for correction lists
        rng = random.Random(2)
        d, b, h, lam = 4, 4, 2, F(1, 8)
        probs = uniform_probs(d)
        checked = 0
        for _ in range(60):
            blocks = []
            for _i in range(h + 1):
                counts = [0] * d
                for _t in range(b):
                    counts[rng.randrange(d)] += 1
                blocks.append(tuple(counts))
            casc = Cascade(blocks, lam)
            run_probe_analyst(casc, d, probs)
            for i in range(1, h):
                models = [u for u, s in casc.corrections[i]]
                if models:
                    e = energy(blocks, i, models)
                    self.assertGreater(
                        e, len(models) * lam * lam / 4)
                    checked += 1
        self.assertGreater(checked, 20)

    def test_potential_increment_identity(self):
        # Phi(s^(j)) - Phi(s^(j-1)) = lam/2 s_j r_j - lam^2/8 G_jj
        blocks = [(2, 1, 1), (3, 1, 0), (0, 2, 2)]
        lam = F(1, 8)
        casc = Cascade(blocks, lam)
        models = [probe_losses(3, 0, F(1, 2), F(1, 2)),
                  probe_losses(3, 1, F(7, 16), F(1, 2))]
        signs = []
        residuals = []
        for u in models:
            r = (empirical_risk(blocks[2], u)
                 - empirical_risk(blocks[1], u)
                 - casc.prediction(1, u))
            residuals.append(r)
            signs.append(1 if r > 0 else -1)
            casc.corrections[1].append((u, signs[-1]))
        gram = gram_matrix(blocks[0], models)
        delta = [empirical_risk(blocks[2], u)
                 - empirical_risk(blocks[1], u) for u in models]

        def phi(x):
            return (lam / 2 * sum(x[i] * delta[i] for i in range(2))
                    - lam * lam / 8 * sum(
                        x[i] * x[j] * gram[i][j]
                        for i in range(2) for j in range(2)))

        s0 = [0, 0]
        s1 = [signs[0], 0]
        s2 = signs[:]
        for prev, cur, j in ((s0, s1, 0), (s1, s2, 1)):
            expect = (lam / 2 * signs[j] * residuals[j]
                      - lam * lam / 8 * gram[j][j])
            self.assertEqual(phi(cur) - phi(prev), expect)

    def test_psd_and_reference_representative(self):
        self.assertTrue(is_psd_exact([[F(2), F(1)], [F(1), F(2)]]))
        self.assertFalse(is_psd_exact([[F(1), F(2)], [F(2), F(1)]]))
        probs = uniform_probs(4)
        models = [probe_losses(4, 0, F(1, 2), F(1, 2))]
        for counts in compositions(3, 4):
            self.assertTrue(
                reference_representative(counts, probs, models))


class TestPaperFormulas(unittest.TestCase):
    def test_h_and_b(self):
        self.assertEqual(paper_h(3, 1), 2)
        self.assertEqual(paper_h(10 ** 6, 1000), 6)
        self.assertEqual(paper_b(10 ** 6, 1000), 10 ** 6 // 7)

    def test_lambda_trivial_regime_huge_n(self):
        self.assertTrue(trivial_regime(10 ** 6, 1000))
        self.assertFalse(trivial_regime(10 ** 9, 1000))
        n_star = min_n_nontrivial(1000)
        self.assertTrue(10 ** 7 < n_star < 10 ** 8)
        self.assertFalse(trivial_regime(n_star, 1000))
        self.assertTrue(trivial_regime(n_star - 1, 1000))

    def test_lambda_decreases_in_n(self):
        vals = [paper_lambda(n, 1000) for n in (10 ** 6, 10 ** 8,
                                                10 ** 10)]
        self.assertEqual(vals, sorted(vals, reverse=True))

    def test_update_budgets(self):
        caps = update_budgets(F(1, 8), k=100, h=4)
        self.assertEqual(caps[0], 8)
        self.assertEqual(caps, [8, 2, 1, 1])
        caps = update_budgets(F(1, 8), k=5, h=2)
        self.assertEqual(caps, [5, 2])

    def test_grid_and_transcript_bounds(self):
        self.assertEqual(grid_size(F(1, 8)), 65)
        bound_top = transcript_bound(F(1, 8), 5, 2, hidden="top")
        self.assertAlmostEqual(bound_top, 651.0, places=6)
        bound_pair = transcript_bound(F(1, 8), 5, 2, level=1)
        self.assertGreater(bound_pair, 10 ** 30)

    def test_theorem21_bound(self):
        # constant 535: bound exceeds 1/2 until n ~ 1e10 for k=1000
        self.assertGreater(theorem21_bound(10 ** 8, 1000), 0.5)
        self.assertLess(theorem21_bound(10 ** 12, 1000), 0.5)


class TestMonteCarlo(unittest.TestCase):
    def test_mc_smoke_and_scaling_direction(self):
        lam_small = F(1, 20)
        r1 = mc_run(600, 16, lam_small, reps=20, seed=3,
                    mechanism="naive")
        r2 = mc_run(9600, 16, lam_small, reps=20, seed=3,
                    mechanism="naive")
        self.assertLess(r2["mean"], r1["mean"])
        r3 = mc_run(2400, 16, F(1, 40), reps=20, seed=3,
                    mechanism="cascade")
        self.assertGreaterEqual(r3["mean_corrections"], 0)
        self.assertEqual(r3["h"], paper_h(2400, 17))


if __name__ == "__main__":
    unittest.main()
