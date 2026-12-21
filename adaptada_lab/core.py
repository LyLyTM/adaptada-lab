"""Exact finite analogue of the cascade for adaptive data analysis.

Paper: Dorner & Hardt, "Adaptive Data Analysis Beyond the Privacy
Barrier" (arXiv:2612.30694v1).  The domain Z is a finite set of d types
with rational population probabilities; a model is a loss vector
u: Z -> [0, 1] with Fraction entries.  Samples are represented by
per-block count vectors, so every mechanism below (naive empirical
leaderboard, Blum-Hardt ladder, and the paper's cascade, Algorithm 1)
is simulated with exact rational arithmetic and distributions over
samples are enumerated exactly with multinomial weights.

Float is used only for the paper's lambda formula (logarithms),
transcript-count bounds (exponentials) and Monte Carlo at larger n.
"""

import math
import random
from fractions import Fraction as F
from itertools import product

# ----------------------------------------------------------------------
# Finite population and samples
# ----------------------------------------------------------------------


def compositions(b, d):
    """All count vectors of b points over d types."""
    if d == 1:
        yield (b,)
        return
    for first in range(b + 1):
        for rest in compositions(b - first, d - 1):
            yield (first,) + rest


def multinomial_weight(counts, probs):
    """Exact probability of a count vector under iid sampling."""
    b = sum(counts)
    w = F(math.factorial(b))
    for c, p in zip(counts, probs):
        w = w / math.factorial(c) * p ** c
    return w


def empirical_risk(counts, losses):
    """R_S(u) for a sample given by counts (exact for Fraction losses)."""
    b = sum(counts)
    return sum(c * u for c, u in zip(counts, losses) if c and u) / b


def population_risk(losses, probs):
    return sum(p * u for p, u in zip(probs, losses))


def uniform_probs(d):
    return tuple(F(1, d) for _ in range(d))


# ----------------------------------------------------------------------
# Mechanisms.  Each takes loss vectors, returns the published score.
# ----------------------------------------------------------------------


class NaiveLeaderboard:
    """Publishes the minimum empirical risk so far (no protection)."""

    def __init__(self, counts):
        self.counts = counts
        self.score = F(1)
        self.candidates = []
        self.scores = []

    def submit(self, losses):
        cand = empirical_risk(self.counts, losses)
        self.candidates.append(cand)
        if cand < self.score:
            self.score = cand
        self.scores.append(self.score)
        return self.score


class Ladder:
    """Blum-Hardt ladder: publish only improvements of at least lam."""

    def __init__(self, counts, lam):
        self.counts = counts
        self.lam = lam
        self.score = F(1)
        self.candidates = []
        self.scores = []
        self.changes = 0

    def submit(self, losses):
        cand = empirical_risk(self.counts, losses)
        self.candidates.append(cand)
        if cand <= self.score - self.lam:
            self.score = cand
            self.changes += 1
        self.scores.append(self.score)
        return self.score


class Cascade:
    """Algorithm 1 of the paper, exact rational arithmetic.

    blocks: counts for S_0 (reference), S_1, ..., S_h, each of size b.
    Ablations: kernel=False forces v_i = 0 (raw checks);
    rounding=False skips the grid Q; margin=False publishes every
    candidate that improves the score at all.
    """

    def __init__(self, blocks, lam, kernel=True, rounding=True,
                 margin=True):
        self.blocks = blocks
        self.h = len(blocks) - 1
        self.b = sum(blocks[0])
        self.lam = lam
        self.kernel = kernel
        self.rounding = rounding
        self.margin = margin
        self.score = F(1)
        self.candidates = []
        self.scores = []
        self.changes = 0
        # corrections[i] = list of (losses, sign) at level i, 1<=i<=h-1
        self.corrections = {i: [] for i in range(1, self.h)}
        self._kernel_cache = {}
        self.break_levels = []   # level i where chain broke (0 = passed)
        self.residuals = []      # residual at break level (or None)

    def _rhat(self, i, losses):
        return empirical_risk(self.blocks[i], losses)

    def kernel_value(self, u, v):
        """K(u, v) = (1/b) sum_{z in S_0} u(z) v(z), equation (1)."""
        key = (u, v)
        val = self._kernel_cache.get(key)
        if val is None:
            val = sum(c * a * bb
                      for c, a, bb in zip(self.blocks[0], u, v)
                      if c and a and bb) / self.b
            self._kernel_cache[key] = val
        return val

    def prediction(self, i, losses):
        """v_i(u) from equation (1); zero under the no-kernel ablation."""
        if not self.kernel:
            return F(0)
        return (self.lam / 2) * sum(
            s * self.kernel_value(losses, u)
            for u, s in self.corrections[i])

    def quantize(self, x):
        """Q(x): clip to [0,1], round down to grid of width lam/8, eq. (2)."""
        x = min(max(x, F(0)), F(1))
        if not self.rounding:
            return x
        step = self.lam / 8
        return step * math.floor(x / step)

    def submit(self, losses):
        i = self.h - 1
        residual = None
        while i > 0:
            r = (self._rhat(i + 1, losses) - self._rhat(i, losses)
                 - self.prediction(i, losses))
            if abs(r) > self.lam:
                s = 1 if r > 0 else -1
                self.corrections[i].append((tuple(losses), s))
                residual = r
                break
            i -= 1
        self.break_levels.append(i)
        self.residuals.append(residual)
        raw = self._rhat(i + 1, losses) + sum(
            self.prediction(j, losses) for j in range(i + 1, self.h))
        cand = self.quantize(raw)
        self.candidates.append(cand)
        threshold = self.score - self.lam if self.margin else self.score
        if cand <= threshold and cand < self.score:
            self.score = cand
            self.changes += 1
        self.scores.append(self.score)
        return self.score

    def correction_counts(self):
        return tuple(len(self.corrections[i]) for i in range(1, self.h))


# ----------------------------------------------------------------------
# Analysts.  An analyst sees only published scores (and knows D).
# ----------------------------------------------------------------------


def probe_losses(d, j, a, w):
    """u(z) = a + w * 1[z != j]: empirical risk reveals freq of type j."""
    return tuple(a if z == j else a + w for z in range(d))


def run_probe_analyst(mech, d, probs, adaptive=True, w=F(1, 2),
                      step=None, exploit_scale=F(1)):
    """Leaderboard attack by sequential probes + adaptive exploit.

    Probe j has offset a_j decreasing in j so each probe can beat the
    running score; the size of the score drop estimates the sample
    frequency of type j.  The analyst then submits the indicator of
    the types estimated to be under-represented in the sample.
    With adaptive=False the final set is fixed in advance (first half
    of the types), isolating the value of adaptivity.
    Returns dict with models, scores, leaderboard error, estimates.
    """
    if step is None:
        step = F(1, 4 * d)
    models, scores = [], []
    estimates = []
    prev = F(1)
    for j in range(d):
        a = F(1, 2) - j * step
        u = probe_losses(d, j, a, w)
        score = mech.submit(u)
        models.append(u)
        scores.append(score)
        if score < prev:
            # candidate was published: emp ~ score = a + w(1 - freq_j)
            est_freq = 1 - (score - a) / w
        else:
            # censored: empirical risk stayed high, freq_j is small;
            # use the boundary value implied by the failed margin
            est_freq = 1 - (prev - a) / w
        estimates.append(est_freq)
        prev = score
    if adaptive:
        chosen = [j for j in range(d) if estimates[j] < probs[j]]
        if not chosen:
            chosen = [min(range(d), key=lambda j: estimates[j])]
        if len(chosen) == d:
            chosen = sorted(range(d),
                            key=lambda j: estimates[j])[: d // 2]
    else:
        chosen = list(range(d // 2))
    u_star = tuple(exploit_scale if z in chosen else F(0)
                   for z in range(d))
    score = mech.submit(u_star)
    models.append(u_star)
    scores.append(score)
    return {
        "models": models,
        "scores": scores,
        "estimates": estimates,
        "chosen": chosen,
        "lberr": leaderboard_error(models, scores, probs),
    }


def run_repeat_analyst(mech, d, probs, rounds=24, eps=F(1, 64)):
    """Submits near-duplicate probes of one type with shrinking offsets.

    Designed to trigger repeated failed checks at the same level from
    a single block disagreement: with the kernel, one correction
    teaches v_i and later duplicates pass; without it, every duplicate
    fails again (the failure mode Section 1.2 warns about).
    """
    models, scores = [], []
    for t in range(rounds):
        a = F(1, 2) - t * eps
        u = probe_losses(d, 0, a, F(1, 2))
        scores.append(mech.submit(u))
        models.append(u)
    return {"models": models, "scores": scores,
            "lberr": leaderboard_error(models, scores, probs)}


def leaderboard_error(models, scores, probs):
    """max_t |R_t - min_{j<=t} R_D(u_j)|, Section 2 definition."""
    best = None
    err = F(0)
    for u, score in zip(models, scores):
        risk = population_risk(u, probs)
        best = risk if best is None else min(best, risk)
        err = max(err, abs(score - best))
    return err


# ----------------------------------------------------------------------
# Exact enumeration over samples
# ----------------------------------------------------------------------


def enumerate_blocks(b, d, probs):
    """Yield (blocks tuple, exact weight) for h+1 blocks handled by caller."""
    comps = [(c, multinomial_weight(c, probs))
             for c in compositions(b, d)]
    return comps


def exact_run(d, b, h, lam, probs=None, analyst="probe",
              mechanisms=("naive", "ladder", "cascade")):
    """Exact distribution summaries over all block samples.

    Naive/ladder pool all (h+1)b points (same total sample); cascade
    uses the block split.  Aggregation uses integer multinomial
    weights divided by d**((h+1)b) at the end (uniform probs), so all
    reported expectations are exact Fractions.
    """
    if probs is None:
        probs = uniform_probs(d)
    uniform = all(p == F(1, d) for p in probs)
    comps = []
    for c in compositions(b, d):
        if uniform:
            coeff = math.factorial(b)
            for x in c:
                coeff //= math.factorial(x)
            comps.append((c, coeff))
        else:
            comps.append((c, multinomial_weight(c, probs)))
    denom = d ** ((h + 1) * b) if uniform else F(1)
    agg = {name: {"lberr": F(0), "lberr_sq": F(0),
                  "p_gt_2lam": F(0), "p_gt_4lam": F(0),
                  "max_lberr": F(0)} for name in mechanisms}
    extra = {"corrections": [F(0)] * max(h - 1, 0),
             "p_any_correction": F(0), "p_cap_reached": F(0),
             "changes_cascade": F(0), "changes_ladder": F(0),
             "top_accurate": F(0), "lemma41_violations": F(0),
             "lberr_top_ok": F(0), "corrections_nokernel": F(0),
             "weight": F(0)}
    caps = update_budgets(lam, k=d + 1, h=h)
    for blocks_w in product(comps, repeat=h + 1):
        blocks = tuple(c for c, _ in blocks_w)
        weight = 1
        for _, wgt in blocks_w:
            weight *= wgt
        extra["weight"] += weight
        pooled = tuple(sum(blocks[i][z] for i in range(h + 1))
                       for z in range(d))
        mechs = {}
        if "naive" in mechanisms:
            mechs["naive"] = NaiveLeaderboard(pooled)
        if "ladder" in mechanisms:
            mechs["ladder"] = Ladder(pooled, lam)
        if "cascade" in mechanisms:
            mechs["cascade"] = Cascade(blocks, lam)
        if "cascade_nokernel" in mechanisms:
            mechs["cascade_nokernel"] = Cascade(blocks, lam,
                                                kernel=False)
        if "cascade_noround" in mechanisms:
            mechs["cascade_noround"] = Cascade(blocks, lam,
                                               rounding=False)
        if "cascade_nomargin" in mechanisms:
            mechs["cascade_nomargin"] = Cascade(blocks, lam,
                                                 margin=False)
        results = {}
        for name, mech in mechs.items():
            if analyst == "probe":
                res = run_probe_analyst(mech, d, probs)
            elif analyst == "nonadaptive":
                res = run_probe_analyst(mech, d, probs, adaptive=False)
            elif analyst == "repeat":
                res = run_repeat_analyst(mech, d, probs)
            else:
                raise ValueError(analyst)
            results[name] = res
            a = agg[name]
            err = res["lberr"]
            a["lberr"] += weight * err
            a["lberr_sq"] += weight * err * err
            if err > 2 * lam:
                a["p_gt_2lam"] += weight
            if err > 4 * lam:
                a["p_gt_4lam"] += weight
            if err > a["max_lberr"]:
                a["max_lberr"] = err
        if "cascade" in mechs:
            casc = mechs["cascade"]
            counts = casc.correction_counts()
            for idx, c in enumerate(counts):
                extra["corrections"][idx] += weight * c
            if any(counts):
                extra["p_any_correction"] += weight
            if any(counts[i] >= caps[i + 1] for i in range(len(counts))):
                extra["p_cap_reached"] += weight
            extra["changes_cascade"] += weight * casc.changes
            models = results["cascade"]["models"]
            top_ok = all(
                abs(empirical_risk(blocks[h], u)
                    - population_risk(u, probs)) <= lam
                for u in models)
            if top_ok:
                extra["top_accurate"] += weight
                extra["lberr_top_ok"] += weight * results["cascade"]["lberr"]
                if results["cascade"]["lberr"] > (h + 1) * lam:
                    extra["lemma41_violations"] += weight
        if "cascade_nokernel" in mechs:
            extra["corrections_nokernel"] += weight * sum(
                mechs["cascade_nokernel"].correction_counts())
        if "ladder" in mechs:
            extra["changes_ladder"] += weight * mechs["ladder"].changes
    for a in agg.values():
        for key in ("lberr", "lberr_sq", "p_gt_2lam", "p_gt_4lam"):
            a[key] = a[key] / denom
    extra["corrections"] = [x / denom for x in extra["corrections"]]
    for key in ("p_any_correction", "p_cap_reached", "changes_cascade",
                "changes_ladder", "top_accurate", "lemma41_violations",
                "lberr_top_ok", "corrections_nokernel", "weight"):
        extra[key] = extra[key] / denom
    return {"mechanisms": agg, "extra": extra, "caps": caps}


# ----------------------------------------------------------------------
# Paper formulas: parameters, budgets, counting bounds
# ----------------------------------------------------------------------


def paper_h(n, k):
    return max(2, math.ceil(math.log(min(k, n), 4)) + 1)


def paper_b(n, k):
    return n // (paper_h(n, k) + 1)


def paper_lambda(n, k, beta=0.05):
    """lambda = 21 sqrt(log(60 k n h / beta) / b), Algorithm 1 line 2."""
    h = paper_h(n, k)
    b = paper_b(n, k)
    return 21.0 * math.sqrt(math.log(60 * k * n * h / beta) / b)


def trivial_regime(n, k, beta=0.05):
    """True when (h+1) lambda >= 1/2: algorithm answers 1/2 throughout."""
    return (paper_h(n, k) + 1) * paper_lambda(n, k, beta) >= 0.5


def min_n_nontrivial(k, beta=0.05):
    lo, hi = 3, 10 ** 12
    while lo < hi:
        mid = (lo + hi) // 2
        if trivial_regime(mid, k, beta):
            lo = mid + 1
        else:
            hi = mid
    return lo


def update_budgets(lam, k, h):
    """C_0 = min{k, floor(1/lam)}, C_i = ceil(C_0 / 4^i), Section 4.2."""
    c0 = min(k, math.floor(1 / lam))
    return [c0] + [math.ceil(c0 / 4 ** i) for i in range(1, h)]


def grid_size(lam):
    """M = |Gamma| = floor(8/lam) + 1, Lemma 6.1."""
    return math.floor(8 / lam) + 1


def transcript_bound(lam, k, h, hidden="pair", level=1):
    """exp(6 C_i nu) hiding a pair, exp(nu) hiding {S_h}; eq. (7)."""
    nu = math.log(1 + 2 * k * grid_size(lam))
    if hidden == "top":
        return math.exp(nu)
    caps = update_budgets(lam, k, h)
    return math.exp(6 * caps[level] * nu)


def theorem21_bound(n, k, beta=0.05, const=535.0):
    """C (log m)^{3/2} sqrt(log(2kn/beta)/n), m = min(k,n)+1."""
    m = min(k, n) + 1
    return (const * math.log(m) ** 1.5
            * math.sqrt(math.log(2 * k * n / beta) / n))


# ----------------------------------------------------------------------
# Energy / mistake bound (Section 5), exact linear algebra
# ----------------------------------------------------------------------


def gram_matrix(block0, models):
    """G_U = I + (1/b) sum_{z in S_0} u(z) u(z)^T, exact Fractions."""
    b = sum(block0)
    c = len(models)
    return [[(F(1) if i == j else F(0))
             + sum(block0[z] * models[i][z] * models[j][z]
                   for z in range(len(block0))) / b
             for j in range(c)] for i in range(c)]


def population_gram(probs, models):
    """Sigma_U = I + E_D[u(z) u(z)^T]."""
    c = len(models)
    return [[(F(1) if i == j else F(0))
             + sum(probs[z] * models[i][z] * models[j][z]
                   for z in range(len(probs)))
             for j in range(c)] for i in range(c)]


def solve_exact(matrix, rhs):
    """Gaussian elimination over Fractions."""
    n = len(rhs)
    aug = [row[:] + [rhs[i]] for i, row in enumerate(matrix)]
    for col in range(n):
        piv = next(r for r in range(col, n) if aug[r][col] != 0)
        aug[col], aug[piv] = aug[piv], aug[col]
        pv = aug[col][col]
        aug[col] = [x / pv for x in aug[col]]
        for r in range(n):
            if r != col and aug[r][col] != 0:
                factor = aug[r][col]
                aug[r] = [x - factor * y
                          for x, y in zip(aug[r], aug[col])]
    return [aug[i][n] for i in range(n)]


def energy(blocks, level, models):
    """E_i(U) = (1/2) Delta_U^T G_U^{-1} Delta_U, Section 5."""
    delta = [empirical_risk(blocks[level + 1], u)
             - empirical_risk(blocks[level], u) for u in models]
    gram = gram_matrix(blocks[0], models)
    sol = solve_exact(gram, delta)
    return sum(d * s for d, s in zip(delta, sol)) / 2


def is_psd_exact(matrix):
    """Exact PSD test via LDL^T decomposition over Fractions."""
    n = len(matrix)
    a = [row[:] for row in matrix]
    for i in range(n):
        if a[i][i] < 0:
            return False
        if a[i][i] == 0:
            if any(a[i][j] != 0 for j in range(n)):
                return False
            continue
        for r in range(i + 1, n):
            factor = a[r][i] / a[i][i]
            for cc in range(i, n):
                a[r][cc] -= factor * a[i][cc]
    return True


def reference_representative(block0, probs, models):
    """Check G_U >= Sigma_U / 2 (Lemma 5.2 event), exact PSD test."""
    gram = gram_matrix(block0, models)
    sigma = population_gram(probs, models)
    diff = [[gram[i][j] - sigma[i][j] / 2 for j in range(len(models))]
            for i in range(len(models))]
    return is_psd_exact(diff)


# ----------------------------------------------------------------------
# Monte Carlo at larger scale (float)
# ----------------------------------------------------------------------


def mc_run(n, d, lam, reps=100, seed=0, mechanism="cascade",
           analyst="probe"):
    """Float Monte Carlo: uniform types, block split by paper h."""
    rng = random.Random(seed)
    probs = uniform_probs(d)
    h = paper_h(n, d + 1)
    b = n // (h + 1)
    errs, corrections, changes = [], [], []
    for _ in range(reps):
        blocks = []
        for _i in range(h + 1):
            counts = [0] * d
            for _t in range(b):
                counts[rng.randrange(d)] += 1
            blocks.append(tuple(counts))
        pooled = tuple(sum(blocks[i][z] for i in range(h + 1))
                       for z in range(d))
        if mechanism == "naive":
            mech = NaiveLeaderboard(pooled)
        elif mechanism == "ladder":
            mech = Ladder(pooled, lam)
        elif mechanism == "cascade":
            mech = Cascade(blocks, lam)
        elif mechanism == "cascade_nokernel":
            mech = Cascade(blocks, lam, kernel=False)
        else:
            raise ValueError(mechanism)
        if analyst == "probe":
            res = run_probe_analyst(mech, d, probs)
        else:
            res = run_probe_analyst(mech, d, probs, adaptive=False)
        errs.append(float(res["lberr"]))
        changes.append(getattr(mech, "changes", 0))
        if isinstance(mech, Cascade):
            corrections.append(sum(mech.correction_counts()))
    errs.sort()
    return {
        "mean": sum(errs) / len(errs),
        "p90": errs[int(0.9 * len(errs))],
        "max": errs[-1],
        "mean_corrections": (sum(corrections) / len(corrections)
                             if corrections else 0.0),
        "mean_changes": sum(changes) / len(changes),
        "h": h, "b": b,
    }
