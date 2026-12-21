"""Benchmark tables for adaptada-lab (exact finite analogue).

Run: python3 benchmarks/bench_adaptada.py
Prints 15 tables.  Exact tables enumerate all block samples with
Fraction arithmetic (d=4 types, uniform population); Monte Carlo
tables are labelled and use float summaries of exact-Fraction runs.
"""

import math
import sys
import time
from fractions import Fraction as F
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from adaptada_lab.core import (  # noqa: E402
    Cascade, compositions, energy, exact_run, grid_size, mc_run,
    min_n_nontrivial, multinomial_weight, paper_b, paper_h,
    paper_lambda, probe_losses, reference_representative,
    run_probe_analyst, theorem21_bound, transcript_bound,
    uniform_probs, update_budgets,
)

CACHE = {}


def exact(d, b, h, lam, analyst="probe",
          mechanisms=("naive", "ladder", "cascade")):
    key = (d, b, h, lam, analyst, mechanisms)
    if key not in CACHE:
        CACHE[key] = exact_run(d=d, b=b, h=h, lam=lam, analyst=analyst,
                               mechanisms=mechanisms)
    return CACHE[key]


def f4(x):
    return f"{float(x):.4f}"


def main():
    t0 = time.time()
    print("== 1. Paper parameters: lambda formula and trivial regime ==")
    print("k=1000, beta=0.05; trivial when (h+1)lambda >= 1/2 "
          "(answer 1/2 always)")
    for n in (10 ** 4, 10 ** 6, 10 ** 8, 10 ** 10, 10 ** 12):
        h = paper_h(n, 1000)
        lam = paper_lambda(n, 1000)
        print(f"n={n:>13,} h={h} b={paper_b(n, 1000):>13,} "
              f"lambda={lam:.4f} (h+1)lambda={(h + 1) * lam:.3f} "
              f"Thm2.1 bound(C=535)={theorem21_bound(n, 1000):.3f}")
    for k in (10, 1000, 10 ** 6):
        print(f"min n non-trivial, k={k:,}: {min_n_nontrivial(k):,}")

    print("\n== 2. Exact leaderboard error, probe analyst, lambda=1/8, "
          "h=2 ==")
    for b in (2, 3):
        r = exact(4, b, 2, F(1, 8),
                  mechanisms=("naive", "ladder", "cascade",
                              "cascade_nokernel"))
        print(f"b={b} (total n={3 * b}): " + "  ".join(
            f"{name} E={f4(a['lberr'])} max={f4(a['max_lberr'])} "
            f"P(>4lam)={f4(a['p_gt_4lam'])}"
            for name, a in r["mechanisms"].items()))

    print("\n== 3. Lambda sweep, exact, b=3, h=2 ==")
    for lam in (F(1, 16), F(1, 8), F(1, 4)):
        r = exact(4, 3, 2, lam,
                  mechanisms=("naive", "ladder", "cascade"))
        print(f"lambda={lam}: " + "  ".join(
            f"{name} E={f4(a['lberr'])}"
            for name, a in r["mechanisms"].items())
            + f"  (h+1)lam={f4(3 * lam)}")

    print("\n== 4. Depth sweep, exact, b=2, lambda=1/8 ==")
    for h in (2, 3, 4):
        r = exact(4, 2, h, F(1, 8), mechanisms=("ladder", "cascade"))
        print(f"h={h} (total n={2 * (h + 1)}): "
              f"ladder E={f4(r['mechanisms']['ladder']['lberr'])} "
              f"cascade E={f4(r['mechanisms']['cascade']['lberr'])} "
              f"E[corr/level]="
              f"{[round(float(x), 3) for x in r['extra']['corrections']]}")

    print("\n== 5. Adaptive vs non-adaptive analyst, exact, b=3, "
          "lambda=1/8 ==")
    for analyst in ("probe", "nonadaptive"):
        r = exact(4, 3, 2, F(1, 8), analyst=analyst)
        print(f"{analyst}: " + "  ".join(
            f"{name} E={f4(a['lberr'])}"
            for name, a in r["mechanisms"].items()))

    print("\n== 6. Cascade ablations, exact, b=3, lambda=1/8 ==")
    r = exact(4, 3, 2, F(1, 8),
              mechanisms=("cascade", "cascade_nokernel",
                          "cascade_noround", "cascade_nomargin"))
    for name, a in r["mechanisms"].items():
        print(f"{name}: E={f4(a['lberr'])} max={f4(a['max_lberr'])}")

    print("\n== 7. Repeat analyst (near-duplicate probes), exact, "
          "b=2, lambda=1/8 ==")
    r = exact(4, 2, 2, F(1, 8), analyst="repeat",
              mechanisms=("naive", "ladder", "cascade",
                          "cascade_nokernel"))
    for name, a in r["mechanisms"].items():
        print(f"{name}: E={f4(a['lberr'])}")
    print(f"E[corrections] kernel={f4(r['extra']['corrections'][0])} "
          f"no-kernel={f4(r['extra']['corrections_nokernel'])}")

    print("\n== 8. Lemma 4.1: top-block accuracy hypothesis, exact, "
          "b=3, h=2 ==")
    for lam in (F(1, 16), F(1, 8), F(1, 4)):
        r = exact(4, 3, 2, lam, mechanisms=("naive", "ladder",
                                            "cascade"))
        ex = r["extra"]
        cond = (ex["lberr_top_ok"] / ex["top_accurate"]
                if ex["top_accurate"] else F(0))
        print(f"lambda={lam}: P(top block lam-accurate)="
              f"{f4(ex['top_accurate'])} "
              f"E[lberr | accurate]={f4(cond)} "
              f"bound (h+1)lam={f4(3 * lam)} "
              f"violations={ex['lemma41_violations']}")

    print("\n== 9. Corrections and caps, exact, b=3, h=2 ==")
    for lam in (F(1, 16), F(1, 8), F(1, 4)):
        r = exact(4, 3, 2, lam, mechanisms=("naive", "ladder",
                                            "cascade"))
        ex = r["extra"]
        print(f"lambda={lam}: caps={r['caps']} "
              f"E[corr level1]={f4(ex['corrections'][0])} "
              f"P(any)={f4(ex['p_any_correction'])} "
              f"P(cap reached)={f4(ex['p_cap_reached'])} "
              f"E[score changes] cascade={f4(ex['changes_cascade'])} "
              f"ladder={f4(ex['changes_ladder'])}")

    # One custom exact pass for tables 10, 12, 13.
    d, b, h, lam = 4, 3, 2, F(1, 8)
    probs = uniform_probs(d)
    comps = [(c, multinomial_weight(c, probs))
             for c in compositions(b, d)]
    ratios, transcripts = [], set()
    ref_viol, ref_tot = F(0), F(0)
    for bw in product(comps, repeat=h + 1):
        blocks = tuple(c for c, _ in bw)
        w = F(1)
        for _, x in bw:
            w *= x
        casc = Cascade(blocks, lam)
        run_probe_analyst(casc, d, probs)
        transcripts.add((casc.correction_counts(),
                         tuple(casc.scores),
                         tuple(casc.break_levels)))
        for i in range(1, h):
            models = [u for u, s in casc.corrections[i]]
            if models:
                e = energy(blocks, i, models)
                ratios.append(float(e / (len(models) * lam * lam / 4)))
                ref_tot += w
                if not reference_representative(blocks[0], probs,
                                                models):
                    ref_viol += w
    ratios.sort()
    print("\n== 10. Lemma 5.1 energy ratio E_i(U)/(c lambda^2/4), "
          "exact enumeration b=3 ==")
    print(f"correction lists={len(ratios)} min={ratios[0]:.3f} "
          f"median={ratios[len(ratios) // 2]:.3f} max={ratios[-1]:.3f} "
          f"(lemma: always > 1)")

    print("\n== 11. Fixed-list energy tail vs Lemma 5.3 bound, "
          "exact, b=3, c=2 ==")
    models = [probe_losses(d, 0, F(1, 2), F(1, 2)),
              probe_losses(d, 1, F(7, 16), F(1, 2))]
    for lam2 in (F(1, 8), F(1, 4), F(1, 2)):
        tail = F(0)
        for bw in product(comps, repeat=3):
            blocks = tuple(c for c, _ in bw)
            w = F(1)
            for _, x in bw:
                w *= x
            if energy(blocks, 1, models) >= 2 * lam2 * lam2 / 4:
                tail += w
        bound = math.exp(-2 * (b * float(lam2) ** 2 / 72 - 2))
        print(f"lambda={lam2}: P(E >= c lambda^2/4)={f4(tail)} "
              f"Lemma 5.3 bound={bound:.2f} (vacuous at this scale)")

    print("\n== 12. Lemma 5.2 reference block G_U >= Sigma_U/2, "
          "exact, b=3 ==")
    print(f"P(not representative and corrections occur)="
          f"{float(ref_viol):.6f}  P(corrections)={f4(ref_tot)}")
    for c in (1, 2, 4):
        print(f"Lemma 5.2 bound c={c}: "
              f"{c * math.exp(-b / (7 * (c + 1))):.3f}")

    print("\n== 13. Transcript counting, exact distinct vs Lemma 6.1 "
          "bounds, b=3 ==")
    print(f"distinct (correction counts, scores, break levels)="
          f"{len(transcripts)}")
    print(f"M=|Gamma|={grid_size(lam)} caps="
          f"{update_budgets(lam, d + 1, h)}")
    print(f"bound hiding {{S_h}}: "
          f"{transcript_bound(lam, d + 1, h, hidden='top'):.1f}")
    print(f"bound hiding pair (level 1): "
          f"{transcript_bound(lam, d + 1, h, level=1):.3e}")

    print("\n== 14. Monte Carlo scaling, d=16, lambda=0.5/sqrt(b), "
          "60 reps ==")
    for n in (600, 2400, 9600):
        hh = paper_h(n, 17)
        bb = n // (hh + 1)
        lam_mc = F(round(0.5 / math.sqrt(bb), 4)).limit_denominator(
            10000)
        row = {}
        for mech in ("naive", "ladder", "cascade"):
            row[mech] = mc_run(n, 16, lam_mc, reps=60, seed=1,
                               mechanism=mech)
        print(f"n={n} h={hh} b={bb} lambda={float(lam_mc):.4f}: "
              + "  ".join(f"{m} mean={row[m]['mean']:.4f} "
                          f"p90={row[m]['p90']:.4f}" for m in row)
              + f"  cascade E[corr]="
                f"{row['cascade']['mean_corrections']:.2f}")

    print("\n== 15. Monte Carlo analyst width, n=2400, "
          "lambda=0.5/sqrt(b), 40 reps ==")
    for dd in (8, 16, 32):
        hh = paper_h(2400, dd + 1)
        bb = 2400 // (hh + 1)
        lam_mc = F(round(0.5 / math.sqrt(bb), 4)).limit_denominator(
            10000)
        row = {}
        for mech in ("naive", "ladder", "cascade",
                     "cascade_nokernel"):
            row[mech] = mc_run(2400, dd, lam_mc, reps=40, seed=1,
                               mechanism=mech)
        print(f"d={dd} h={hh} b={bb} lambda={float(lam_mc):.4f}: "
              + "  ".join(f"{m} mean={row[m]['mean']:.4f}" for m in row))

    print(f"\ntotal {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
