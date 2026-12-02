"""Planned scorer for the common-rate, localisation and false-alarm endpoints (analysis_plan.md, Sections 4-5).

Definitions (frozen):
- Score: native detector score clipped to [0, 1] as float32. A pixel is positive if score >= tau.
- Rate: image-macro clean-region FPR over the rate population (the nominal fields of one
  repetition): mean over fields of |{p in C_f : s_p >= tau}| / |C_f|, equal field weights.
- Attainable rate levels: cutting at tau in (v_{k+1}, v_k], where v_1 > v_2 > ... are the
  distinct clean-region values of the rate population, attains r_k. Whole tie groups stay together.
- Eligible truth: 8-connected component of the HR defect mask with >= 4 pixels.
- Predicted component: 8-connected component of the positive mask with >= min_area pixels
  (primary 4; sensitivity 1).
- Localised hit (primary, individual-defect call): eligible truth matched one-to-one to a predicted
  component at IoU >= 0.10 by maximum-cardinality bipartite matching.
- Touch (secondary): eligible truth containing at least one positive pixel (any component size).
- False alarm: predicted component (>= min_area) on a clean field; on a defect field only a
  component lying wholly inside the valid clean region C. Components are labelled before any
  clipping to C.
- Admissible cut set for a target t: every tau whose attained rate lies in the tolerance window
  W = [(1 - delta) t, (1 + delta) t], delta = 0.10. If no attainable level lies in W, the set is
  the strict level (largest r_k <= t) plus the liberal level (smallest r_k >= t), and the result is
  flagged outside_tolerance.
- Within the admissible set, the localised-hit count is not monotone in tau. Its exact minimum and
  maximum are found by evaluating every distinct positive mask in the set: the mask changes only
  at the distinct score values of the population pixels lying inside the admissible tau range.
- Zero-rate plateau (Amendment 2): when the zero-rate level belongs to the admissible set, every cut
  tau > v_1 attains rate 0, so the admissible tau range is unbounded above. Higher cuts can still
  remove pixels outside C (truths, non-C pixels, other fields). The sweep therefore starts from the
  empty mask (tau = +inf) and visits every distinct score value above the lower bound.
- Headline rule (Amendment 2): headline_from_sweeps / headline_decision accept only the ten
  canonical repetitions per schedule, with an explicit comparability flag per repetition; any
  other input raises InvalidHeadlineInput. A schedule that is absent (fit unavailable) withdraws
  the directional wording.
- Fail-closed inputs (Amendment 3, A3.4): a score map that is not finite (NaN or +-inf), not 2-D, or
  whose shape differs from its masks raises InvalidScoreMap when the Field is built (make_field and
  the Field constructor both check, so the check cannot be bypassed). InvalidScoreMap blocks every
  endpoint of that arm and repetition. Headline bounds must be (L, U) pairs of plain integers;
  booleans, floats, strings, None and pairs of other length raise InvalidHeadlineInput.
- Bounded sweep work (Amendment 3, A3.6): sweep_plan() counts, before any mask is evaluated, the
  exact number of per-field evaluations the sweep will make, and splits the descending cut values
  into chunks of at most max_evals evaluations. sweep_chunk() evaluates one chunk (its first mask is
  recomputed from scratch); merge_sweeps() combines chunks. Min and max over a union of cut ranges
  equal the min and max over the parts, so the chunked result equals the single sweep exactly;
  sweep() is the one-chunk case.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

REPETITIONS = (7, 11, 13, 17, 19, 23, 29, 31, 37, 41)  # the ten canonical repetitions

EIGHT = np.ones((3, 3), dtype=bool)
IOU_MIN = 0.10
TRUTH_MIN_AREA = 4
PRED_MIN_AREA = 4
TOLERANCE = 0.10
PRIMARY_TARGET = 3e-4
SENSITIVITY_TARGET = 1e-4
CURVE_TARGETS = (1e-5, 3e-5, 1e-4, 2e-4, 3e-4, 5e-4, 1e-3, 2e-3, 5e-3)


class InvalidScoreMap(ValueError):
    """A score map is non-finite or malformed; every endpoint of the affected arm and repetition is blocked."""


def check_score(score: np.ndarray, shape: tuple[int, ...] | None = None) -> np.ndarray:
    a = np.asarray(score)
    if a.ndim != 2:
        raise InvalidScoreMap(f"score map has {a.ndim} dimensions; expected 2")
    if shape is not None and a.shape != tuple(shape):
        raise InvalidScoreMap(f"score map shape {a.shape} differs from mask shape {tuple(shape)}")
    if not np.issubdtype(a.dtype, np.floating) and not np.issubdtype(a.dtype, np.integer) and a.dtype != bool:
        raise InvalidScoreMap(f"score map dtype {a.dtype} is not numeric")
    bad = int(np.size(a) - np.count_nonzero(np.isfinite(a)))
    if bad:
        raise InvalidScoreMap(f"score map holds {bad} non-finite values")
    return a


def clip_score(score: np.ndarray) -> np.ndarray:
    return np.clip(check_score(score).astype(np.float32), 0.0, 1.0)


def truth_labels(defect_mask: np.ndarray) -> tuple[np.ndarray, int]:
    """Label eligible truths only (8-connected, >= 4 px); ineligible components get label 0."""
    lab, n = ndimage.label(np.asarray(defect_mask) > 0, structure=EIGHT)
    if n == 0:
        return lab, 0
    areas = np.bincount(lab.ravel(), minlength=n + 1)
    keep = np.zeros(n + 1, dtype=np.int64)
    k = 0
    for c in range(1, n + 1):
        if areas[c] >= TRUTH_MIN_AREA:
            k += 1
            keep[c] = k
    return keep[lab], k


@dataclass
class FieldEval:
    hits: int            # localised hits (one-to-one, IoU >= 0.10)
    touches: int         # eligible truths with >= 1 positive pixel
    false_alarms: int    # whole components counted under the false-alarm rule
    fp_clean: int        # positive pixels inside C
    tp_pixels: int       # positive pixels inside eligible truths


@dataclass
class Field:
    """One field of a population, with its precomputed masks."""

    score: np.ndarray                # clipped float32 scores
    clean: np.ndarray                # bool, valid clean region C
    tlab: np.ndarray                 # eligible-truth labels
    n_truth: int
    is_defect_field: bool
    n_clean: int = field(init=False)
    truth_area: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        check_score(self.score, np.shape(self.clean))
        if np.shape(self.tlab) != np.shape(self.clean):
            raise InvalidScoreMap(f"truth label shape {np.shape(self.tlab)} differs from clean mask {np.shape(self.clean)}")
        if np.asarray(self.score).dtype != np.float32 or float(np.min(self.score)) < 0.0 or float(np.max(self.score)) > 1.0:
            raise InvalidScoreMap("Field.score must be clipped float32 in [0, 1] (use make_field)")
        self.clean = np.asarray(self.clean, dtype=bool)
        self.n_clean = int(self.clean.sum())
        self.truth_area = np.bincount(self.tlab.ravel(), minlength=self.n_truth + 1)


def make_field(score: np.ndarray, defect_mask: np.ndarray, clean_mask: np.ndarray) -> Field:
    check_score(score, np.shape(defect_mask))
    if np.shape(clean_mask) != np.shape(defect_mask):
        raise InvalidScoreMap("clean and defect mask shapes differ")
    tlab, n = truth_labels(defect_mask)
    return Field(clip_score(score), np.asarray(clean_mask) > 0, tlab, n, bool(np.asarray(defect_mask).any()))


def evaluate_mask(f: Field, pred: np.ndarray, min_area: int = PRED_MIN_AREA) -> FieldEval:
    """Evaluate one positive mask of one field (no clipping before labelling)."""
    plab, pn = ndimage.label(pred, structure=EIGHT)
    fp_clean = int((pred & f.clean).sum())
    if pn == 0:
        return FieldEval(0, 0, 0, fp_clean, 0)
    parea = np.bincount(plab.ravel(), minlength=pn + 1)
    big = parea >= min_area
    big[0] = False
    # false alarms
    if f.is_defect_field:
        outside = np.bincount(plab[~f.clean].ravel(), minlength=pn + 1)
        fa = int(np.sum(big & (outside == 0)))
    else:
        fa = int(big.sum())
    touches = 0
    hits = 0
    tp_pixels = 0
    if f.n_truth:
        tl = f.tlab
        inside = tl > 0
        tp_pixels = int((pred & inside).sum())
        touched = np.unique(tl[pred & inside])
        touches = int(touched.size)
        # IoU between eligible truths and predicted components of >= min_area
        sel = inside & (plab > 0)
        if sel.any():
            t_idx = tl[sel]
            p_idx = plab[sel]
            ok = big[p_idx]
            t_idx, p_idx = t_idx[ok], p_idx[ok]
            if t_idx.size:
                key = t_idx.astype(np.int64) * (pn + 1) + p_idx
                uk, inter = np.unique(key, return_counts=True)
                ti, pi = uk // (pn + 1), uk % (pn + 1)
                iou = inter / (f.truth_area[ti] + parea[pi] - inter)
                good = iou >= IOU_MIN
                if good.any():
                    ti, pi = ti[good] - 1, pi[good] - 1
                    m = csr_matrix((np.ones(ti.size), (ti, pi)), shape=(f.n_truth, pn))
                    match = maximum_bipartite_matching(m, perm_type="column")
                    hits = int(np.sum(match >= 0))
    return FieldEval(hits, touches, fa, fp_clean, tp_pixels)


def evaluate_cut(fields: list[Field], tau: float, min_area: int = PRED_MIN_AREA) -> list[FieldEval]:
    return [evaluate_mask(f, f.score >= np.float32(tau), min_area) for f in fields]


# ---------------------------------------------------------------- rate levels and brackets


@dataclass
class RateLevels:
    values: np.ndarray   # distinct clean values, descending (v_1 > v_2 > ...)
    rates: np.ndarray    # attained rate r_k when cutting at tau = v_k (k = 1..K)

    def rate_at(self, tau: float) -> float:
        """Attained rate of an arbitrary cut tau (rate of the smallest v_k >= tau)."""
        # number of levels with v_k >= tau
        k = int(np.searchsorted(-self.values, -np.float32(tau), side="right"))
        return 0.0 if k == 0 else float(self.rates[k - 1])


def rate_levels(fields: list[Field]) -> RateLevels:
    """Exact attainable image-macro clean FPR levels of a rate population."""
    nf = len(fields)
    vals, wts = [], []
    for f in fields:
        v = f.score[f.clean]
        vals.append(v)
        wts.append(np.full(v.size, 1.0 / (nf * max(f.n_clean, 1)), dtype=np.float64))
    v = np.concatenate(vals)
    w = np.concatenate(wts)
    order = np.argsort(-v, kind="stable")
    v, w = v[order], w[order]
    uniq, first = np.unique(-v, return_index=True)  # ascending in -v  => descending in v
    distinct = -uniq
    csum = np.cumsum(w)
    # rate at v_k includes every pixel with value >= v_k: last index of the tie group
    last = np.r_[first[1:], v.size] - 1
    return RateLevels(distinct.astype(np.float32), csum[last])


@dataclass
class Bracket:
    target: float
    strict_rate: float
    strict_tau: float
    liberal_rate: float | None
    liberal_tau: float | None
    window: tuple[float, float]
    window_levels: int
    outside_tolerance: bool
    tau_hi: float          # admissible cuts satisfy tau <= tau_hi; +inf when the zero-rate level is admissible
    tau_lo_exclusive: float  # admissible cuts satisfy tau > tau_lo_exclusive
    rate_min: float        # smallest attained rate in the admissible set
    rate_max: float        # largest attained rate in the admissible set
    zero_rate_admissible: bool = False


def bracket(levels: RateLevels, target: float, tolerance: float = TOLERANCE) -> Bracket:
    v, r = levels.values, levels.rates
    eps = 1e-12 * max(target, 1e-300)
    lo_w, hi_w = (1 - tolerance) * target, (1 + tolerance) * target
    # strict: largest r_k <= target (zero-rate cut if none)
    below = np.nonzero(r <= target + eps)[0]
    if below.size:
        ks = int(below[-1])
        strict_rate, strict_tau = float(r[ks]), float(v[ks])
    else:
        ks = -1
        strict_rate, strict_tau = 0.0, float(np.nextafter(np.float32(v[0]), np.float32(np.inf)))
    above = np.nonzero(r >= target - eps)[0]
    kl = int(above[0]) if above.size else None
    liberal_rate = float(r[kl]) if kl is not None else None
    liberal_tau = float(v[kl]) if kl is not None else None
    inw = np.nonzero((r >= lo_w - eps) & (r <= hi_w + eps))[0]
    # zero-rate level counts as inside the window only if lo_w <= 0 (never for t > 0)
    if inw.size:
        kmin, kmax = int(inw[0]), int(inw[-1])
        outside = False
    else:
        kmin = ks if ks >= 0 else None
        kmax = kl if kl is not None else (ks if ks >= 0 else None)
        outside = True
    # kmin is None only when the zero-rate level is admissible: every tau > v_1 attains rate 0, so the
    # admissible range is unbounded above (the empty mask is admissible).
    zero_ok = kmin is None
    tau_hi = float("inf") if zero_ok else float(v[kmin])
    if kmax is not None:
        tau_lo_ex = float(v[kmax + 1]) if kmax + 1 < v.size else -np.inf
    else:
        tau_lo_ex = float(v[0])     # zero-rate level only: tau > v_1
    rate_min = 0.0 if zero_ok else float(r[kmin])
    rate_max = float(r[kmax]) if kmax is not None else 0.0
    return Bracket(target, strict_rate, strict_tau, liberal_rate, liberal_tau, (lo_w, hi_w),
                   int(inw.size), outside, tau_hi, tau_lo_ex, rate_min, rate_max, zero_ok)


# ---------------------------------------------------------------- exact sweep over the admissible set


@dataclass
class SweepResult:
    bracket: Bracket
    n_masks: int                    # distinct population masks evaluated
    hits_min: int
    hits_max: int
    touches_min: int
    touches_max: int
    fa_min: int
    fa_max: int
    rate_min: float
    rate_max: float
    hits_at_tau_hi: int
    hits_at_lowest: int
    per_mask: list[dict] = field(default_factory=list)


@dataclass
class SweepPlan:
    """Exact sweep work, counted before any mask is evaluated (Amendment 3, A3.6)."""

    values: np.ndarray                 # distinct cut values inside the admissible range, descending
    fields_per_value: list[list[int]]  # fields whose mask changes at each value
    n_fields: int
    chunk_starts: list[int]            # index into values where each chunk starts
    chunk_evals: list[int]             # per-field evaluations of each chunk
    total_evals_single: int            # evaluations of the one-chunk sweep
    max_evals: int | None


def _range_values(fields: list[Field], br: Bracket) -> tuple[np.ndarray, list[list[int]]]:
    unbounded = not np.isfinite(br.tau_hi)
    hi = None if unbounded else np.float32(br.tau_hi)
    lo = br.tau_lo_exclusive
    events: dict[float, list[int]] = {}
    for i, f in enumerate(fields):
        s = f.score
        sel = np.ones(s.shape, bool) if unbounded else (s < hi)
        if np.isfinite(lo):
            sel &= s > np.float32(lo)
        for u in np.unique(s[sel]):
            events.setdefault(float(u), []).append(i)
    vals = np.array(sorted(events, reverse=True), dtype=np.float64)
    return vals, [events[float(u)] for u in vals]


def sweep_plan(rate_fields: list[Field], other_fields: list[Field], br: Bracket, max_evals: int | None = None) -> SweepPlan:
    """Count the sweep's per-field evaluations and split the cut values into chunks of at most max_evals.

    The first chunk evaluates every field once at tau_hi (or the empty mask) and then each field at each
    of its own cut values. A later chunk evaluates every field once from scratch at its first value and
    then each field at its own later values. A single value is never split, so a chunk may exceed
    max_evals only when one value alone does (reported by chunk_evals).
    """
    fields = rate_fields + other_fields
    nf = len(fields)
    vals, fpv = _range_values(fields, br)
    total = nf + sum(len(x) for x in fpv)
    if max_evals is None or total <= max_evals:
        return SweepPlan(vals, fpv, nf, [0], [total], total, max_evals)
    if max_evals <= nf:
        raise ValueError(f"max_evals {max_evals} must exceed the number of fields {nf}")
    starts, evals = [0], []
    cur = nf + (len(fpv[0]) if len(fpv) else 0)
    for k in range(1, len(vals)):
        add = len(fpv[k])
        if cur + add > max_evals:
            evals.append(cur)
            starts.append(k)
            cur = nf                 # the chunk's first mask is recomputed for every field
        else:
            cur += add
    evals.append(cur)
    return SweepPlan(vals, fpv, nf, starts, evals, total, max_evals)


def _totals(evals: list[FieldEval], rate_fields: list[Field]):
    nr = len(rate_fields)
    h = sum(e.hits for e in evals[:nr])
    t = sum(e.touches for e in evals[:nr])
    fa = sum(e.false_alarms for e in evals)
    rate = float(np.mean([e.fp_clean / max(f.n_clean, 1) for e, f in zip(evals[:nr], rate_fields)]))
    return h, t, fa, rate


def sweep_chunk(rate_fields: list[Field], other_fields: list[Field], br: Bracket, plan: SweepPlan, k: int,
                min_area: int = PRED_MIN_AREA, keep_trace: bool = False) -> SweepResult:
    """Exact min / max over the masks of chunk k of the plan."""
    fields = rate_fields + other_fields
    a = plan.chunk_starts[k]
    b = plan.chunk_starts[k + 1] if k + 1 < len(plan.chunk_starts) else len(plan.values)
    trace = []
    if k == 0:
        if not np.isfinite(br.tau_hi):
            cur = [evaluate_mask(f, np.zeros(f.score.shape, bool), min_area) for f in fields]
            tau0 = float("inf")
        else:
            cur = [evaluate_mask(f, f.score >= np.float32(br.tau_hi), min_area) for f in fields]
            tau0 = float(br.tau_hi)
        first_event = a
    else:
        tau0 = float(plan.values[a])
        cur = [evaluate_mask(f, f.score >= np.float32(tau0), min_area) for f in fields]
        first_event = a + 1
    h, t, fa, rate = _totals(cur, rate_fields)
    h_first = h
    if keep_trace:
        trace.append({"tau": tau0, "hits": h, "touches": t, "false_alarms": fa, "rate": rate})
    hmin = hmax = h
    tmin = tmax = t
    famin = famax = fa
    rmin = rmax = rate
    n_masks = 1
    for j in range(first_event, b):
        u = np.float32(plan.values[j])
        for i in plan.fields_per_value[j]:
            cur[i] = evaluate_mask(fields[i], fields[i].score >= u, min_area)
        h, t, fa, rate = _totals(cur, rate_fields)
        n_masks += 1
        hmin, hmax = min(hmin, h), max(hmax, h)
        tmin, tmax = min(tmin, t), max(tmax, t)
        famin, famax = min(famin, fa), max(famax, fa)
        rmin, rmax = min(rmin, rate), max(rmax, rate)
        if keep_trace:
            trace.append({"tau": float(plan.values[j]), "hits": h, "touches": t, "false_alarms": fa, "rate": rate})
    return SweepResult(br, n_masks, hmin, hmax, tmin, tmax, famin, famax, rmin, rmax, h_first, h, trace)


def merge_sweeps(parts: list[SweepResult]) -> SweepResult:
    """Combine the chunk results of one plan, in chunk order."""
    if not parts:
        raise ValueError("no chunk results")
    br = parts[0].bracket
    trace = [x for p in parts for x in p.per_mask]
    return SweepResult(br, sum(p.n_masks for p in parts), min(p.hits_min for p in parts), max(p.hits_max for p in parts),
                       min(p.touches_min for p in parts), max(p.touches_max for p in parts),
                       min(p.fa_min for p in parts), max(p.fa_max for p in parts),
                       min(p.rate_min for p in parts), max(p.rate_max for p in parts),
                       parts[0].hits_at_tau_hi, parts[-1].hits_at_lowest, trace)


def sweep(rate_fields: list[Field], other_fields: list[Field], br: Bracket, min_area: int = PRED_MIN_AREA,
          keep_trace: bool = False, max_evals: int | None = None) -> SweepResult:
    """Exact min / max of hits, touches and false alarms over every cut of the admissible set.

    rate_fields: the population that defines the rate and holds the eligible truths (nominal fields).
    other_fields: further fields whose false alarms are counted at the same cut (clean fields).
    The sweep starts from the mask at tau_hi (the empty mask when the range is unbounded above) and
    re-evaluates each field at each of its own distinct score values inside the range, in descending
    order. With max_evals the same masks are evaluated in chunks (sweep_plan); the result is identical.
    """
    plan = sweep_plan(rate_fields, other_fields, br, max_evals)
    parts = [sweep_chunk(rate_fields, other_fields, br, plan, k, min_area, keep_trace)
             for k in range(len(plan.chunk_starts))]
    return merge_sweeps(parts)


# ---------------------------------------------------------------- brute-force reference (validation only)


def direct_rates(rate_fields: list[Field], taus: np.ndarray) -> np.ndarray:
    """Image-macro clean FPR of each cut, counted per field from its own sorted clean scores.

    Independent of rate_levels (no pooled sort, no cumulative weights)."""
    taus = np.asarray(taus, dtype=np.float64)
    acc = np.zeros(taus.size, dtype=np.float64)
    for f in rate_fields:
        cs = np.sort(f.score[f.clean].astype(np.float64))
        n_ge = cs.size - np.searchsorted(cs, taus, side="left")
        acc += n_ge / max(f.n_clean, 1)
    return acc / len(rate_fields)


def brute_force(rate_fields: list[Field], other_fields: list[Field], target: float,
                tolerance: float = TOLERANCE, min_area: int = PRED_MIN_AREA) -> dict:
    """Independent oracle: enumerate every distinct mask, keep the admissible ones, recompute each from scratch.

    It does not use bracket(), rate_levels() or tau_hi. Candidate cuts are every distinct score value of
    every field plus tau = +inf (the empty mask). Each candidate's rate is counted directly. The admissible
    set is defined from the target alone: rates inside [(1 - tol) t, (1 + tol) t]; if none, the rates equal
    to the strict level (largest rate <= t, zero included) or the liberal level (smallest rate >= t).
    """
    fields = rate_fields + other_fields
    allv = np.unique(np.concatenate([f.score.ravel() for f in fields])).astype(np.float64)
    taus = np.r_[allv, np.inf]
    rates = direct_rates(rate_fields, taus)
    eps = 1e-12 * max(target, 1e-300)
    lo_w, hi_w = (1 - tolerance) * target, (1 + tolerance) * target
    inw = (rates >= lo_w - eps) & (rates <= hi_w + eps)
    outside = not bool(inw.any())
    if outside:
        strict = rates[rates <= target + eps].max()
        above = rates[rates >= target - eps]
        keep = np.isclose(rates, strict, rtol=1e-9, atol=0.0)
        if above.size:
            keep |= np.isclose(rates, above.min(), rtol=1e-9, atol=0.0)
    else:
        keep = inw
    cand = taus[keep]
    nr = len(rate_fields)
    out = {"hits": [], "touches": [], "fa": [], "rate": []}
    for u in cand:
        ev = ([evaluate_mask(f, np.zeros(f.score.shape, bool), min_area) for f in fields] if np.isinf(u)
              else evaluate_cut(fields, float(u), min_area))
        out["hits"].append(sum(e.hits for e in ev[:nr]))
        out["touches"].append(sum(e.touches for e in ev[:nr]))
        out["fa"].append(sum(e.false_alarms for e in ev))
        out["rate"].append(float(np.mean([e.fp_clean / max(f.n_clean, 1) for e, f in zip(ev[:nr], rate_fields)])))
    return {"n_masks": int(cand.size), "outside_tolerance": outside, "includes_empty_mask": bool(np.isinf(cand).any()),
            "hits_min": min(out["hits"]), "hits_max": max(out["hits"]),
            "touches_min": min(out["touches"]), "touches_max": max(out["touches"]),
            "fa_min": min(out["fa"]), "fa_max": max(out["fa"]),
            "rate_min": min(out["rate"]), "rate_max": max(out["rate"])}


def brute_force_levels(rate_fields: list[Field], taus: np.ndarray) -> np.ndarray:
    """Direct rate of each cut (validation of rate_levels)."""
    return np.array([np.mean([((f.score >= np.float32(t)) & f.clean).sum() / max(f.n_clean, 1)
                              for f in rate_fields]) for t in taus])


# ---------------------------------------------------------------- paired bounds and decision rule


def paired_bounds(learned: SweepResult, reference: SweepResult) -> tuple[int, int]:
    """Conservative per-repetition bounds on (learned - reference) localised hits."""
    return learned.hits_min - reference.hits_max, learned.hits_max - reference.hits_min


def t_interval(x: list[float] | np.ndarray, conf: float = 0.95) -> tuple[float, float, float]:
    from scipy import stats

    x = np.asarray(x, dtype=float)
    m = float(x.mean())
    if x.size < 2:
        return m, float("nan"), float("nan")
    half = float(stats.t.ppf(0.5 + conf / 2, x.size - 1) * x.std(ddof=1) / np.sqrt(x.size))
    return m, m - half, m + half


SCHEDULES = ("submitted", "longer")


class InvalidHeadlineInput(ValueError):
    """The headline rule was given anything other than the ten canonical paired repetitions with flags."""


def _check_reps(name: str, keys) -> None:
    ks = set(keys)
    if ks != set(REPETITIONS):
        raise InvalidHeadlineInput(f"{name}: repetitions {sorted(ks)} != the ten canonical {list(REPETITIONS)}; "
                                   "the analysis is never reduced to fewer repetitions (plan Section 9)")


def _is_count(v) -> bool:
    """A plain integer count: int or numpy integer, never a boolean (bool is a subclass of int)."""
    return isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_))


def _check_pair(s: str, rep: int, pair) -> None:
    """(L, U) must be a tuple or list of exactly two plain integers with L <= U (Amendment 3, A3.4)."""
    if not isinstance(pair, (tuple, list)) or len(pair) != 2:
        raise InvalidHeadlineInput(f"bounds[{s}][{rep}] = {pair!r} is not an (L, U) pair")
    L, U = pair
    if not (_is_count(L) and _is_count(U)):
        raise InvalidHeadlineInput(f"bounds[{s}][{rep}] = {pair!r}: L and U must be plain integers (no bool, float, str, None)")
    if L > U:
        raise InvalidHeadlineInput(f"bounds[{s}][{rep}] = {pair!r} is inverted (L > U)")


def headline_decision(bounds_by_schedule: dict[str, dict[int, tuple[int, int]] | None],
                      comparable: dict[str, dict[int, bool]]) -> dict:
    """Frozen rule (analysis_plan.md, Amendment 1, A1.1; input checks of Amendment 2).

    bounds_by_schedule: {"submitted": {rep: (L, U)}, "longer": {rep: (L, U)}} for one learned method
      against bicubic, one detector, the primary target. A schedule whose fit is unavailable is absent
      (or None); the outcome is then 'withdrawn_missing_schedule'.
    comparable: {schedule: {rep: bool}}, True when every compared arm of that repetition lies inside the
      tolerance window. Required for every present schedule and every repetition; never defaulted.
    Raises InvalidHeadlineInput for an unknown schedule, a repetition set other than the ten canonical
    repetitions, a missing or non-boolean flag, or a non-integer or inverted (L > U) bound.
    """
    if not isinstance(bounds_by_schedule, dict):
        raise InvalidHeadlineInput("bounds_by_schedule must be a dict {schedule: {repetition: (L, U)} or None}")
    extra = set(bounds_by_schedule) - set(SCHEDULES)
    if extra:
        raise InvalidHeadlineInput(f"unknown schedules {sorted(extra)}")
    present = [s for s in SCHEDULES if bounds_by_schedule.get(s) is not None]
    if not isinstance(comparable, dict):
        raise InvalidHeadlineInput("comparable must be a dict {schedule: {repetition: bool}}")
    for s in present:
        b = bounds_by_schedule[s]
        if not isinstance(b, dict):
            raise InvalidHeadlineInput(f"bounds[{s}] must be a dict {{repetition: (L, U)}}")
        _check_reps(f"bounds[{s}]", b.keys())
        if s not in comparable or not isinstance(comparable[s], dict):
            raise InvalidHeadlineInput(f"comparability flags missing for schedule {s}")
        _check_reps(f"comparable[{s}]", comparable[s].keys())
        for rep in REPETITIONS:
            if not isinstance(comparable[s][rep], (bool, np.bool_)):
                raise InvalidHeadlineInput(f"comparable[{s}][{rep}] is not a boolean")
            _check_pair(s, rep, b[rep])
    res: dict = {"per_schedule": {}, "schedules_present": present}
    if len(present) < len(SCHEDULES):
        res["outcome"] = "withdrawn_missing_schedule"
        return res
    fewer = more = True
    for s in SCHEDULES:
        L = [int(bounds_by_schedule[s][r][0]) for r in REPETITIONS]
        U = [int(bounds_by_schedule[s][r][1]) for r in REPETITIONS]
        mU, _, uU = t_interval(U)
        mL, lL, _ = t_interval(L)
        not_comp = [r for r in REPETITIONS if not comparable[s][r]]
        res["per_schedule"][s] = {
            "mean_L": mL, "lower95_L": lL, "mean_U": mU, "upper95_U": uU,
            "reps_U_lt_0": int(sum(u < 0 for u in U)), "reps_L_gt_0": int(sum(lv > 0 for lv in L)),
            "n": len(U), "per_repetition": {str(r): [L[i], U[i]] for i, r in enumerate(REPETITIONS)},
            "repetitions_outside_tolerance": not_comp,
            "zero_variance_U": bool(np.std(U) == 0), "zero_variance_L": bool(np.std(L) == 0),
        }
        fewer &= (uU < 0)
        more &= (lL > 0)
    if any(res["per_schedule"][s]["repetitions_outside_tolerance"] for s in SCHEDULES):
        res["outcome"] = "unresolved_rate_not_comparable"
    elif fewer:
        res["outcome"] = "fewer"
    elif more:
        res["outcome"] = "more"
    else:
        res["outcome"] = "unresolved"
    return res


def headline_from_sweeps(sweeps: dict[str, dict[int, tuple[SweepResult, SweepResult]] | None]) -> dict:
    """Headline rule computed from the sweeps themselves, so bounds and flags cannot be supplied apart.

    sweeps: {schedule: {rep: (learned SweepResult, bicubic SweepResult)}} at the primary target.
    """
    bounds: dict = {}
    comp: dict = {}
    for s, per in sweeps.items():
        if per is None:
            bounds[s] = None
            continue
        bounds[s], comp[s] = {}, {}
        for rep, (learned, ref) in per.items():
            for sw in (learned, ref):
                if abs(sw.bracket.target - PRIMARY_TARGET) > 1e-18:
                    raise InvalidHeadlineInput(f"{s}/{rep}: sweep target {sw.bracket.target} is not the primary target")
            bounds[s][rep] = paired_bounds(learned, ref)
            comp[s][rep] = not (learned.bracket.outside_tolerance or ref.bracket.outside_tolerance)
    return headline_decision(bounds, comp)
