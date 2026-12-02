"""Recompute the numeric cells of every retained table from the staged per-repetition rows, and check them.

Reads only the companion's artifacts (tables and the audited Carinthia-S field list). Each check belongs to one
display (its id is listed in data_display_manifest.csv). A summary cell is recomputed from the rows it summarises
(sums, means, population standard deviations, minima and maxima, and two-sided 95% t-limits over the ten
repetitions) and compared with the staged summary row; decision and comparability labels are re-derived with the
frozen rules; quoted headline values are also checked at the precision the text uses. Every nonblank decision
label of the denoising table is re-derived from its repetition rows with the rule that applies to it
(d_denoising_labels). Descriptive text and provenance columns are not checked (CONTENTS.md lists the exceptions).

Usage:
    python companion/verify_tables.py --artifacts artifacts --out outputs/table_check.json [--display ID]
        [--label-coverage outputs/denoising_label_coverage.csv]
Exit status 0 only if every check passes.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as t_dist

REPS = (7, 11, 13, 17, 19, 23, 29, 31, 37, 41)
REPS_S = [str(r) for r in REPS]
HEAD_ARMS = ("bicubic_reference", "sr_lite", "sr_lite_long", "naf_refit", "naf_refit_long", "true_hr")
LEARNED = ("sr_lite", "sr_lite_long", "naf_refit", "naf_refit_long")
CHECKS: list[dict] = []
DISPLAY = "?"


def chk(name, got, want, tol=1e-9):
    try:
        g, w = float(got), float(want)
        ok = bool(np.isclose(g, w, rtol=0, atol=tol)) or (np.isnan(g) and np.isnan(w))   # undefined in both
    except (TypeError, ValueError):
        ok = False
    CHECKS.append({"display": DISPLAY, "check": name, "recomputed": got, "staged": want, "ok": ok})


def flag(name, got, want, ok):
    CHECKS.append({"display": DISPLAY, "check": name, "recomputed": str(got), "staged": str(want), "ok": bool(ok)})


def t95(x):
    x = np.asarray(x, dtype=float)
    half = float(t_dist.ppf(0.975, x.size - 1) * x.std(ddof=1) / np.sqrt(x.size))
    return float(x.mean()), float(x.mean()) - half, float(x.mean()) + half


def read(p: Path) -> pd.DataFrame:
    return pd.read_csv(p, low_memory=False)


# ------------------------------------------------------------------ common-rate tables (residual detector)

def per_rep(cn, arm, target, cut):
    d = cn[(cn.arm == arm) & np.isclose(cn.target.astype(float), target) & (cn.cut == cut)
           & cn.repetition.astype(str).isin(REPS_S)]
    return d.set_index(d.repetition.astype(str)).loc[REPS_S]


def total_row(cn, arm, target, cut):
    d = cn[(cn.arm == arm) & np.isclose(cn.target.astype(float), target) & (cn.cut == cut)
           & (cn.repetition == "all_10_sum_counts_mean_rates")]
    return d.iloc[0]


def strict_totals(cn, arms, targets, quoted):
    for arm in arms:
        for t in targets:
            p, s = per_rep(cn, arm, t, "strict_fewest"), total_row(cn, arm, t, "strict_fewest")
            for col in ("hits_min4", "touches", "eligible_truths"):
                chk(f"{arm} {t:g} strict-cut {col} = sum of repetitions", p[col].astype(int).sum(), s[col], 0)
            chk(f"{arm} {t:g} mean attained rate = mean of repetitions", p.attained_nominal_rate.mean(),
                s.attained_nominal_rate, 1e-15)
            if (arm, t) in quoted:
                h, tc = quoted[(arm, t)]
                chk(f"{arm} {t:g} quoted hits {h}", s.hits_min4, h, 0)
                if tc is not None:
                    chk(f"{arm} {t:g} quoted touches {tc}", s.touches, tc, 0)


def recount_LU(loc, cn, arm, ref, target, endpoint):
    """Per-repetition paired bounds (learned - reference) from the per-repetition ranges and cuts."""
    def lrows(a):
        d = loc[(loc.arm == a) & (loc.min_area == 4) & np.isclose(loc.target.astype(float), target)
                & loc.repetition.astype(str).isin(REPS_S)]
        return d.set_index(d.repetition.astype(str)).loc[REPS_S]
    if endpoint == "hit_admissible_set_min4":
        le, bi = lrows(arm), lrows(ref)
        return (le.hits_min - bi.hits_max).to_numpy(float), (le.hits_max - bi.hits_min).to_numpy(float)
    sf = lambda a: per_rep(cn, a, target, "strict_fewest").touches.to_numpy(float)    # noqa: E731
    lm = lambda a: per_rep(cn, a, target, "liberal_most").touches.to_numpy(float)     # noqa: E731
    return sf(arm) - lm(ref), lm(arm) - sf(ref)


def bounds_rows(pb, loc, cn, arms, status, targets, endpoints):
    for arm in arms:
        for t in targets:
            for ep in endpoints:
                r = pb[(pb.learned_arm == arm) & (pb.reference_arm == "bicubic_reference") & (pb.status == status)
                       & np.isclose(pb.target.astype(float), t) & (pb.endpoint == ep) & (pb.population == "nominal")]
                if len(r) != 1:
                    flag(f"{arm} {t:g} {ep} {status} row unique", len(r), 1, False)
                    continue
                r = r.iloc[0]
                L, U = recount_LU(loc, cn, arm, "bicubic_reference", t, ep)
                for i, rep in enumerate(REPS):
                    chk(f"{arm} {t:g} {ep} L r{rep}", L[i], r[f"L_r{rep:02d}"], 0)
                    chk(f"{arm} {t:g} {ep} U r{rep}", U[i], r[f"U_r{rep:02d}"], 0)
                mL, lL, _ = t95(L)
                mU, _, uU = t95(U)
                for c, v in (("mean_L", mL), ("lower95_L", lL), ("mean_U", mU), ("upper95_U", uU)):
                    chk(f"{arm} {t:g} {ep} {c}", v, r[c], 1e-9)
                chk(f"{arm} {t:g} {ep} reps_U_lt_0", int((U < 0).sum()), r.reps_U_lt_0, 0)
                chk(f"{arm} {t:g} {ep} reps_L_gt_0", int((L > 0).sum()), r.reps_L_gt_0, 0)


def d_common_rate(A):
    global DISPLAY
    cr = A / "tables" / "common_rate"
    cn, loc, pb = read(cr / "counts.csv"), read(cr / "localization.csv"), read(cr / "paired_bounds.csv")
    DISPLAY = "tab_common_rate"
    quoted = {("bicubic_reference", 3e-4): (15, 238), ("sr_lite", 3e-4): (4, 130), ("sr_lite_long", 3e-4): (1, 92),
              ("naf_refit", 3e-4): (2, 122), ("naf_refit_long", 3e-4): (4, 133), ("true_hr", 3e-4): (130, 334),
              ("bicubic_reference", 1e-4): (13, None), ("sr_lite", 1e-4): (3, None), ("sr_lite_long", 1e-4): (0, None),
              ("naf_refit", 1e-4): (0, None), ("naf_refit_long", 1e-4): (1, None), ("true_hr", 1e-4): (57, None)}
    strict_totals(cn, HEAD_ARMS, (3e-4, 1e-4), quoted)
    bounds_rows(pb, loc, cn, LEARNED, "confirmatory", (3e-4, 1e-4), ("hit_admissible_set_min4", "touch_plateau_ends"))
    for meth in ("sr_lite", "naf_refit"):
        for t in (3e-4, 1e-4):
            for ep in ("hit_admissible_set_min4", "touch_plateau_ends"):
                two = pb[(pb.status == "confirmatory_two_schedule_decision") & (pb.method == meth)
                         & np.isclose(pb.target.astype(float), t) & (pb.endpoint == ep)].iloc[0]
                both = []
                for s, arm in (("submitted", meth), ("longer", meth + "_long")):
                    one = pb[(pb.learned_arm == arm) & (pb.status == "confirmatory") & np.isclose(pb.target.astype(float), t)
                             & (pb.endpoint == ep) & (pb.population == "nominal")].iloc[0]
                    chk(f"{meth} {t:g} {ep} two-schedule upper95_U_{s}", one.upper95_U, two[f"upper95_U_{s}"], 1e-12)
                    both.append(one.upper95_U < 0)
                flag(f"{meth} {t:g} {ep} decision 'fewer' iff both upper limits < 0", two.outcome,
                     "fewer" if all(both) else "not fewer", (two.outcome == "fewer") == all(both))
    for arm, q in (("sr_lite", -0.69), ("sr_lite_long", -0.71), ("naf_refit", -0.54), ("naf_refit_long", -0.52)):
        r = pb[(pb.learned_arm == arm) & (pb.status == "confirmatory") & np.isclose(pb.target.astype(float), 3e-4)
               & (pb.endpoint == "hit_admissible_set_min4") & (pb.population == "nominal")].iloc[0]
        chk(f"{arm} 3e-4 quoted upper 95% limit of U {q}", round(float(r.upper95_U), 2), q, 0)

    DISPLAY = "tab_track_b_main"
    strict_totals(cn, ("deeplabv3", "joint"), (3e-4, 1e-4),
                  {("deeplabv3", 3e-4): (198, 225), ("joint", 3e-4): (53, 179)})
    bounds_rows(pb, loc, cn, ("deeplabv3", "joint"), "track_b", (3e-4, 1e-4),
                ("hit_admissible_set_min4", "touch_plateau_ends"))
    for arm, ep, col, q in (("deeplabv3", "hit_admissible_set_min4", "lower95_L", 14.40),
                            ("joint", "hit_admissible_set_min4", "lower95_L", 1.81),
                            ("joint", "touch_plateau_ends", "upper95_U", -4.81)):
        r = pb[(pb.learned_arm == arm) & (pb.status == "track_b") & np.isclose(pb.target.astype(float), 3e-4)
               & (pb.endpoint == ep)].iloc[0]
        chk(f"{arm} 3e-4 {ep} quoted {col} {q}", round(float(r[col]), 2), q, 0)

    DISPLAY = "tab_false_alarms"
    fr = read(cr / "alarms_froc.csv")
    quoted = {"bicubic_reference": 1.257, "sr_lite": 1.846, "sr_lite_long": 2.629, "naf_refit": 2.038,
              "naf_refit_long": 2.058, "deeplabv3": 0.003, "joint": 1.339}
    for arm, q in quoted.items():
        rows = fr[(fr.arm == arm) & np.isclose(fr.curve_target.astype(float), 3e-4)]
        m = rows[rows.repetition.astype(str) == "mean_of_10"].iloc[0]
        p = rows[rows.repetition.astype(str).isin(REPS_S)]
        chk(f"{arm} repetitions", len(p), 10, 0)
        for col in ("fa_per_field_composite_min4", "fa_per_clean_field_min4", "fa_per_nominal_field_min4",
                    "fa_per_field_composite_min1"):
            chk(f"{arm} {col} = mean of repetitions", p[col].mean(), m[col], 1e-12)
        chk(f"{arm} quoted composite {q}", round(float(m.fa_per_field_composite_min4), 3), q, 0)

    DISPLAY = "tab_frozen_policy_transfer"
    quoted = {"bicubic_reference": (12, 156), "sr_lite": (2, 72), "sr_lite_long": (0, 47), "naf_refit": (0, 76),
              "naf_refit_long": (2, 93), "deeplabv3": (171, 198), "joint": (82, 196)}
    for arm, (h, tc) in quoted.items():
        p = cn[(cn.arm == arm) & (cn.cut == "frozen_policy") & cn.repetition.astype(str).isin(REPS_S)]
        s = cn[(cn.arm == arm) & (cn.cut == "frozen_policy") & (cn.repetition == "all_10_sum_counts_mean_rates")].iloc[0]
        chk(f"{arm} frozen-policy repetitions", len(p), 10, 0)
        chk(f"{arm} frozen-policy hits = sum", p.hits_min4.sum(), s.hits_min4, 0)
        chk(f"{arm} frozen-policy touches = sum", p.touches.sum(), s.touches, 0)
        chk(f"{arm} frozen-policy mean nominal FPR = mean", p.attained_nominal_rate.mean(), s.attained_nominal_rate, 1e-15)
        chk(f"{arm} quoted frozen-policy hits {h}", s.hits_min4, h, 0)
        chk(f"{arm} quoted frozen-policy touches {tc}", s.touches, tc, 0)


def summary_vs_reps(df, keys, value_col, label, extra=()):
    """Summary rows (repetition == 'summary') against the t-summary of their ten per-repetition values."""
    n = 0
    for k, g in df.groupby(list(keys), dropna=False):
        s = g[g.repetition.astype(str) == "summary"]
        p = g[g.repetition.astype(str).isin(REPS_S)]
        if len(s) != 1 or len(p) != 10 or p[value_col].isna().any() or pd.isna(s.iloc[0]["mean"]):
            continue
        s = s.iloc[0]
        m, lo, hi = t95(p[value_col])
        name = f"{label} {'|'.join(str(x) for x in k)}"
        chk(f"{name} mean", m, s["mean"], 1e-12)
        # limits checked on every row; a zero-variance row has the degenerate interval [mean, mean]
        chk(f"{name} lower95", lo, s["lower95"], 1e-12)
        chk(f"{name} upper95", hi, s["upper95"], 1e-12)
        for c, v in (("n_pos", (p[value_col] > 0).sum()), ("n_neg", (p[value_col] < 0).sum()),
                     ("n_zero", (p[value_col] == 0).sum())):
            if c in s and not pd.isna(s[c]):
                chk(f"{name} {c}", v, s[c], 0)
        for c in extra:
            if c in s and not pd.isna(s[c]):
                src = "lanczos" if c == "lanczos_sum" else "denoise_lanczos"
                chk(f"{name} {c}", p[src].sum(), s[c], 1e-9)
        n += 1
    return n


def d_denoising_fidelity(A):
    global DISPLAY
    cr = A / "tables" / "common_rate"
    DISPLAY = "tab_denoising"
    d = read(cr / "denoising.csv")
    d = d[d.rule.isin(["shared_frozen_lanczos_rule", "matched_3e-04", "matched_1e-04", "image_domain",
                       "image_domain_release_gaussian_sensitivity"])]
    n = summary_vs_reps(d, ("rule", "split", "quantity"), "difference_denoise_minus_lanczos", "denoising",
                        ("lanczos_sum", "denoise_sum"))
    flag("denoising summaries recomputed (count)", n, "> 0", n > 0)
    # every summary row is either recomputed above or is a bounds or statement row checked below
    summ = d[d.repetition.astype(str) == "summary"]
    n_bounds = int(summ.quantity.str.endswith("_bounds").sum())
    flag("denoising summaries: point summaries recomputed + bounds rows = all summary rows of these rules",
         n + n_bounds, len(summ), n + n_bounds == len(summ))
    for rule in ("matched_3e-04", "matched_1e-04"):
        for split in ("nominal", "weak"):
            g = d[(d.rule == rule) & (d.split == split)]

            def v(q, arm):
                x = g[(g.quantity == q) & g.repetition.astype(str).isin(REPS_S)]
                return x.set_index(x.repetition.astype(str)).loc[REPS_S][arm].to_numpy(float)
            for q, (Lp, Up) in (("hit_admissible_set_min4_bounds",
                                 (v("hits_admissible_min", "denoise_lanczos") - v("hits_admissible_max", "lanczos"),
                                  v("hits_admissible_max", "denoise_lanczos") - v("hits_admissible_min", "lanczos"))),
                                ("touch_plateau_ends_bounds",
                                 (v("touches_strict_fewest", "denoise_lanczos") - v("touches_liberal_most", "lanczos"),
                                  v("touches_liberal_most", "denoise_lanczos") - v("touches_strict_fewest", "lanczos")))):
                s = g[(g.quantity == q) & (g.repetition.astype(str) == "summary")].iloc[0]
                mL, lL, _ = t95(Lp)
                mU, _, uU = t95(Up)
                for c, val in (("mean_L", mL), ("lower95_L", lL), ("mean_U", mU), ("upper95_U", uU)):
                    if np.isnan(val) and np.isnan(float(s[c])):
                        flag(f"{rule} {split} {q} {c} (zero variance)", "nan", "nan", True)
                    else:
                        chk(f"{rule} {split} {q} {c}", val, s[c], 1e-9)
                chk(f"{rule} {split} {q} reps_U_lt_0", int((Up < 0).sum()), s.reps_U_lt_0, 0)
                chk(f"{rule} {split} {q} reps_L_gt_0", int((Lp > 0).sum()), s.reps_L_gt_0, 0)
    cn = read(cr / "counts.csv")
    for arm, h, tc in (("lanczos", 12, 176), ("denoise_lanczos", 12, 134)):
        s = total_row(cn, arm, 1e-4, "strict_fewest")
        p = per_rep(cn, arm, 1e-4, "strict_fewest")
        chk(f"{arm} 1e-4 strict hits = sum", p.hits_min4.sum(), s.hits_min4, 0)
        chk(f"{arm} 1e-4 strict touches = sum", p.touches.sum(), s.touches, 0)
        chk(f"{arm} 1e-4 quoted hits {h}", s.hits_min4, h, 0)
        chk(f"{arm} 1e-4 quoted touches {tc}", s.touches, tc, 0)

    f = read(cr / "fidelity_signal.csv")
    for kind, disp in (("fidelity_pair", "tab_fidelity"), ("signal_pair", "tab_signal")):
        DISPLAY = disp
        g = f[f.kind == kind]
        n = summary_vs_reps(g, ("arm_or_pair", "split", "quantity"), "difference", kind)
        flag(f"{kind} summaries recomputed (count)", n, "> 0", n > 0)
    DISPLAY = "tab_fidelity"
    fid = f[(f.kind == "fidelity") & (f.quantity == "windowed_ssim") & (f.split == "nominal")]
    pair = f[(f.kind == "fidelity_pair") & (f.quantity == "windowed_ssim") & (f.split == "nominal")]
    for arm, q in (("sr_lite", 0.216), ("sr_lite_long", 0.290), ("naf_refit", 0.218), ("naf_refit_long", 0.233)):
        a = fid[(fid.arm_or_pair == arm) & fid.repetition.astype(str).isin(REPS_S)].set_index("repetition").value
        b = fid[(fid.arm_or_pair == "bicubic_reference") & fid.repetition.astype(str).isin(REPS_S)].set_index("repetition").value
        p = pair[(pair.arm_or_pair == f"{arm} - bicubic_reference") & pair.repetition.astype(str).isin(REPS_S)]
        p = p.set_index("repetition").difference
        chk(f"{arm} per-repetition SSIM difference = arm - bicubic (max abs)",
            float(np.max(np.abs((a - b).loc[p.index] - p))), 0.0, 1e-12)
        s = pair[(pair.arm_or_pair == f"{arm} - bicubic_reference") & (pair.repetition.astype(str) == "summary")].iloc[0]
        chk(f"{arm} quoted windowed-SSIM difference {q}", round(float(s["mean"]), 3), q, 0)
        chk(f"{arm} higher in 10 of 10", s.n_pos, 10, 0)


# ------------------------------------------------------------------ denoising decision labels (Q4)
# Every nonblank `outcome` of denoising.csv is re-derived from the per-repetition rows beneath it with the frozen
# Q4 rules, and every such label must be mapped to exactly one rule:
# - paired point interval (shared frozen Lanczos rule; matched-rate counts and false alarms; image domain; the
#   release-Gaussian image-domain sensitivity): with D = Denoise+Lanczos - Lanczos per repetition and the two-sided
#   95% t-limits of mean D, "lowers" if the upper limit < 0, "raises" if the lower limit > 0, else "unresolved".
#   A repetition value that is undefined (an image-domain ratio with no defined component) makes the limits
#   undefined, and the label is then "unresolved", as in the frozen code; the undefined-component counts are kept.
# - admissible-hit bounds (matched rates): per repetition L = Denoise min hits - Lanczos max hits and
#   U = Denoise max hits - Lanczos min hits over the admissible sets; "unresolved_rate_not_comparable" if either arm
#   has no attainable level inside +-10% of the target in any repetition (re-derived from the strict and liberal
#   attained rates), else "fewer" if the upper limit of mean U < 0, "more" if the lower limit of mean L > 0, else
#   "unresolved".
# - touch bounds (matched rates): L = Denoise strict-cut touches - Lanczos liberal-cut touches, U = Denoise
#   liberal-cut touches - Lanczos strict-cut touches; same limits, no rate gate.
# - rare count: a hit or touch contrast whose counts summed over ten repetitions and both arms are below 10 is
#   flagged rare (it carries no claim; the label is still derived).
# - statements: false-alarm reduction is "supported" only if the shared-rule false alarms (>= 4 px) of that split
#   are "lowers"; faint-signal loss only if the weak image-domain contrast is "lowers" and the upper limit of mean
#   U_touch at the weak-matched 3e-4 bracket is < 0.
DEN_RULES = ("shared_frozen_lanczos_rule", "matched_3e-04", "matched_1e-04", "image_domain")
DEN_EXTRA_RULES = ("image_domain_release_gaussian_sensitivity", "statement")
DEN_LABELS: list[dict] = []          # one record per re-derived label (written with --label-coverage)


def _den_rows(d, rule, split, q):
    x = d[(d.rule == rule) & (d.split == split) & (d.quantity == q) & d.repetition.astype(str).isin(REPS_S)]
    if len(x) != 10:
        return None
    x = x.set_index(x.repetition.astype(str)).loc[REPS_S]
    return x.lanczos.to_numpy(float), x.denoise_lanczos.to_numpy(float), x.difference_denoise_minus_lanczos.to_numpy(float)


def _point_label(diff):
    _, lo, hi = t95(diff)
    return ("lowers" if hi < 0 else "raises" if lo > 0 else "unresolved"), lo, hi


def _bound_label(Lb, Ub, comparable_all):
    _, lL, _ = t95(Lb)
    _, _, uU = t95(Ub)
    if comparable_all is False:
        return "unresolved_rate_not_comparable", lL, uU
    return ("fewer" if uU < 0 else "more" if lL > 0 else "unresolved"), lL, uU


def _rate_outside(strict_rate, liberal_rate, t):
    """No attainable level inside [0.9 t, 1.1 t] (the frozen bracket rule), from the strict and liberal rates."""
    eps = 1e-12 * t
    inw = lambda r: (r >= 0.9 * t - eps) & (r <= 1.1 * t + eps)          # noqa: E731
    lib_in = np.where(np.isnan(liberal_rate), False, inw(np.nan_to_num(liberal_rate, nan=-1.0)))
    return ~(inw(strict_rate) | lib_in)


def _is_count(rule, q):
    if rule == "shared_frozen_lanczos_rule":
        return q in ("touches", "hits_min4", "hits_min1")
    return rule.startswith("matched_") and q.startswith(("touches_", "hits_min4_", "hits_min1_"))


def d_denoising_labels(A):
    global DISPLAY
    DISPLAY = "tab_denoising"
    cr = A / "tables" / "common_rate"
    d = read(cr / "denoising.csv")
    pb = read(cr / "paired_bounds.csv")
    loc = read(cr / "localization.csv")
    DEN_LABELS.clear()
    summ = d[d.repetition.astype(str) == "summary"]
    labelled = summ[summ.outcome.notna() & (summ.outcome.astype(str) != "")]
    derived: dict = {}

    def record(r, rule_applied, want, extra="", group=None):
        got = str(r.outcome)
        key = f"{r.rule}|{r.split}|{r.quantity}"
        flag(f"denoising label {key} ({rule_applied})", want, got, want == got)
        DEN_LABELS.append({"rule": r.rule, "split": r.split, "quantity": r.quantity,
                           "group": group or ("four_display_rules" if r.rule in DEN_RULES else "additional_retained"),
                           "rule_applied": rule_applied, "staged_label": got, "recomputed_label": want,
                           "agree": want == got, "detail": extra})
        derived[key] = want

    order = sorted(labelled.index, key=lambda i: (labelled.loc[i, "rule"] == "statement",
                                                   labelled.loc[i, "rule"] == DEN_EXTRA_RULES[0]))
    for i in order:
        r = labelled.loc[i]
        rule, split, q = r.rule, r.split, r.quantity
        if rule in DEN_RULES + (DEN_EXTRA_RULES[0],) and not q.endswith("_bounds"):
            src = _den_rows(d, rule, split, q)
            if src is None:
                flag(f"denoising label {rule}|{split}|{q} has ten repetition rows", "missing", 10, False)
                continue
            lz, dz, diff = src
            dd = dz - lz
            ok_diff = bool(np.all(np.isclose(dd, diff, rtol=0, atol=1e-12) | (np.isnan(dd) & np.isnan(diff))))
            flag(f"denoising {rule}|{split}|{q} differences = Denoise - Lanczos", ok_diff, True, ok_diff)
            want, lo, hi = _point_label(dd)
            extra = f"lower95={lo:.6g}; upper95={hi:.6g}; undefined repetition values={int(np.isnan(dd).sum())}"
            if _is_count(rule, q):
                rare = bool(lz.sum() + dz.sum() < 10)
                flag(f"denoising {rule}|{split}|{q} rare (counts both arms < 10)", rare, r.rare, str(rare) == str(r.rare))
                extra += f"; rare={rare} (rare carries no claim)"
                kind = "paired point interval; rare-count flag"
            elif rule.startswith("image_domain"):
                kind = "image-domain paired point interval"
            else:
                kind = "paired point interval"
            if q == "ratio":   # undefined components are excluded per field; the counts stay with the summary row
                for c in ("undefined_ratio_lanczos", "undefined_ratio_denoise"):
                    v = float(r[c])
                    flag(f"denoising {rule}|{split}|ratio {c} is a count", v, ">= 0 integer", v >= 0 and v == int(v))
                extra += (f"; undefined components lanczos={int(float(r.undefined_ratio_lanczos))}, "
                          f"denoise={int(float(r.undefined_ratio_denoise))}; score separation only, no claim")
                kind = "image-domain paired point interval; undefined-ratio handling"
            record(r, kind, want, extra)
            if rule == DEN_EXTRA_RULES[0]:
                prim = derived.get(f"image_domain|{split}|{q}")
                flag(f"denoising {rule}|{split}|{q} primary_outcome = re-derived image-domain label", prim,
                     r.primary_outcome, prim == r.primary_outcome)
                same = want == prim
                flag(f"denoising {rule}|{split}|{q} same_outcome_as_primary", same, r.same_outcome_as_primary,
                     str(same) == str(r.same_outcome_as_primary))
        elif rule.startswith("matched_") and q in ("hit_admissible_set_min4_bounds", "touch_plateau_ends_bounds"):
            t = float(rule.split("_", 1)[1])
            v = {}
            for qq in ("hits_admissible_min", "hits_admissible_max", "touches_strict_fewest", "touches_liberal_most",
                       "strict_rate", "liberal_rate"):
                lz, dz, _ = _den_rows(d, rule, split, qq)
                v[qq] = {"lanczos": lz, "denoise_lanczos": dz}
            out_l = _rate_outside(v["strict_rate"]["lanczos"], v["liberal_rate"]["lanczos"], t)
            out_d = _rate_outside(v["strict_rate"]["denoise_lanczos"], v["liberal_rate"]["denoise_lanczos"], t)
            not_comp = out_l | out_d
            p = pb[(pb.contrast == "denoise_lanczos - lanczos") & (pb.population == split)
                   & np.isclose(pb.target.astype(float), t)
                   & (pb.endpoint == ("hit_admissible_set_min4" if q.startswith("hit") else "touch_plateau_ends"))]
            if q.startswith("hit"):
                Lb = v["hits_admissible_min"]["denoise_lanczos"] - v["hits_admissible_max"]["lanczos"]
                Ub = v["hits_admissible_max"]["denoise_lanczos"] - v["hits_admissible_min"]["lanczos"]
                cnt = v["hits_admissible_max"]["lanczos"].sum() + v["hits_admissible_max"]["denoise_lanczos"].sum()
                want, lL, uU = _bound_label(Lb, Ub, not bool(not_comp.any()))
                kind = "admissible-hit bounds; rate-comparability gate; rare-count flag"
                if split == "nominal":   # cross-check the re-derived rate gate with the staged bracket flags
                    for arm, o in (("lanczos", out_l), ("denoise_lanczos", out_d)):
                        lr = loc[(loc.arm == arm) & (loc.min_area == 4) & np.isclose(loc.target.astype(float), t)
                                 & loc.repetition.astype(str).isin(REPS_S)]
                        lr = lr.set_index(lr.repetition.astype(str)).loc[REPS_S]
                        st = lr.outside_tolerance.astype(str).str.lower().eq("true").to_numpy()
                        flag(f"denoising {rule}|nominal {arm} no-admissible-cut flags = bracket flags",
                             o.tolist(), st.tolist(), bool((o == st).all()))
            else:
                Lb = v["touches_strict_fewest"]["denoise_lanczos"] - v["touches_liberal_most"]["lanczos"]
                Ub = v["touches_liberal_most"]["denoise_lanczos"] - v["touches_strict_fewest"]["lanczos"]
                cnt = v["touches_liberal_most"]["lanczos"].sum() + v["touches_liberal_most"]["denoise_lanczos"].sum()
                want, lL, uU = _bound_label(Lb, Ub, None)
                kind = "touch bounds (plateau ends); rare-count flag"
            rare = bool(cnt < 10)
            flag(f"denoising {rule}|{split}|{q} rare (counts both arms < 10)", rare, r.rare, str(rare) == str(r.rare))
            if len(p) == 1:
                p = p.iloc[0]
                chk(f"denoising {rule}|{split}|{q} repetitions without an admissible cut = paired-bounds row",
                    int(not_comp.sum()), p.reps_outside_tolerance, 0)
                chk(f"denoising {rule}|{split}|{q} count sum = paired-bounds row", cnt, p.count_sum_both_arms, 0)
                flag(f"denoising {rule}|{split}|{q} label = paired-bounds outcome", want, p.outcome, want == p.outcome)
            else:
                flag(f"denoising {rule}|{split}|{q} paired-bounds row unique", len(p), 1, False)
            record(r, kind, want, f"lower95_L={lL:.6g}; upper95_U={uU:.6g}; reps without admissible cut="
                                  f"{int(not_comp.sum())}; count sum={int(cnt)}; rare={rare}")
            derived[f"{rule}|{split}|{q}|upper95_U"] = uU
        elif rule == "statement":
            if q == "false_alarm_reduction_statement":
                s = derived.get(f"shared_frozen_lanczos_rule|{split}|fa_per_field_min4")
                want = "supported" if s == "lowers" else "not_supported"
                record(r, "statement: false-alarm reduction needs shared-rule false alarms 'lowers'", want,
                       f"shared-rule fa_per_field_min4 = {s}")
            elif q == "faint_signal_loss_statement":
                c = derived.get("image_domain|weak|contrast")
                u = derived.get("matched_3e-04|weak|touch_plateau_ends_bounds|upper95_U")
                want = "supported" if (c == "lowers" and u is not None and u < 0) else "not_supported"
                record(r, "statement: faint-signal loss needs weak contrast 'lowers' and weak 3e-4 U_touch limit < 0",
                       want, f"weak contrast = {c}; weak 3e-4 upper95_U_touch = {u}")
            else:
                flag(f"denoising label {rule}|{split}|{q} mapped to a rule", "unmapped", "mapped", False)
        else:
            flag(f"denoising label {rule}|{split}|{q} mapped to a rule", "unmapped", "mapped", False)
    _den_paired_bounds_rows(d, pb, loc, read(cr / "counts.csv"), record)
    # completeness: a summary row carries a label exactly when its quantity is a contrast with a decision rule;
    # rates, thresholds, admissible-range ends and exact-level ends are values only
    values_only = summ.quantity.isin(["strict_rate", "liberal_rate", "hits_admissible_min", "hits_admissible_max",
                                      "strict_tau_native", "liberal_tau_native"]) | \
        summ.quantity.str.fullmatch(r"(strict|liberal)_level_hits_min[14]_(lo|hi)")
    has = summ.outcome.notna() & (summ.outcome.astype(str) != "")
    bad = summ[has == values_only]
    flag("denoising summary rows carry a label exactly when a decision rule applies", len(bad), 0, len(bad) == 0)
    n4 = sum(x["group"] == "four_display_rules" for x in DEN_LABELS)
    flag("denoising labels of the four display rules re-derived (count)", n4,
         int(labelled.rule.isin(DEN_RULES).sum()), n4 == int(labelled.rule.isin(DEN_RULES).sum()) and n4 > 0)
    n_den = sum(x["group"] != "paired_bounds_rows" for x in DEN_LABELS)
    flag("every nonblank denoising label mapped and re-derived (count)", n_den, len(labelled), n_den == len(labelled))
    pbl = pb[pb.contrast == DEN_PB_CONTRAST]
    pbl = pbl[pbl.outcome.notna() & (pbl.outcome.astype(str) != "")]
    n_pb = sum(x["group"] == "paired_bounds_rows" for x in DEN_LABELS)
    flag("every nonblank denoising paired-bounds label re-derived (count)", n_pb, len(pbl), n_pb == len(pbl) > 0)


# Every row of paired_bounds.csv with contrast "denoise_lanczos - lanczos" (the Q4(b) rows under the denoising table:
# nominal and weak, both targets; hits >= 4 px, the hits >= 1 px sensitivity on nominal fields, and touches) is
# recomputed from the per-repetition rows: L_r and U_r per repetition, mean, both 95% limits of L and U, sign counts,
# zero-variance flags, the count sum of both arms and the rare flag, the reference-floor count (Lanczos minimum hits 0)
# and the number of repetitions without an admissible cut. Nominal hit rows use the localisation rows of their
# component size (min_area 4 or 1) and nominal touch rows the strict-fewest and liberal-most count rows; weak rows use
# the weak split-matched repetition rows of denoising.csv, the only release rows with the weak brackets. The label is
# re-derived with the Q1 hit rule (rate gate, then fewer / more / unresolved) or the Q2 touch rule. Not checked:
# reps_wide_bracket on the weak rows (the release holds no weak bracket widths; it is 0 in all staged rows and enters
# no rule).
DEN_PB_CONTRAST = "denoise_lanczos - lanczos"


def _den_paired_bounds_rows(d, pb, loc, cn, record):
    rows = pb[pb.contrast == DEN_PB_CONTRAST]
    flag("denoising paired-bounds rows present", len(rows), "> 0", len(rows) > 0)
    for _, r in rows.iterrows():
        t, pop, ep = float(r.target), r.population, r.endpoint
        rule = f"matched_{t:.0e}"          # matched_3e-04, matched_1e-04
        tag = f"paired_bounds {DEN_PB_CONTRAST}|{pop}|{t:g}|{ep}"
        hit = ep.startswith("hit_admissible_set_")
        if pop == "nominal" and hit:
            ma = 1 if ep == "hit_admissible_set_min1_sensitivity" else 4

            def lrows(arm, ma=ma):
                x = loc[(loc.arm == arm) & (loc.min_area == ma) & np.isclose(loc.target.astype(float), t)
                        & loc.repetition.astype(str).isin(REPS_S)]
                return x.set_index(x.repetition.astype(str)).loc[REPS_S]
            lz, dz = lrows("lanczos"), lrows("denoise_lanczos")
            L = (dz.hits_min - lz.hits_max).to_numpy(float)
            U = (dz.hits_max - lz.hits_min).to_numpy(float)
            cnt = float(lz.hits_max.sum() + dz.hits_max.sum())
            floor = int((lz.hits_min == 0).sum())
            not_comp = (lz.outside_tolerance.astype(str).str.lower().eq("true").to_numpy()
                        | dz.outside_tolerance.astype(str).str.lower().eq("true").to_numpy())
            wide = int((lz.wide.astype(str).str.lower().eq("true").to_numpy()
                        | dz.wide.astype(str).str.lower().eq("true").to_numpy()).sum())
        elif pop == "nominal":
            L, U = recount_LU(loc, cn, "denoise_lanczos", "lanczos", t, "touch_plateau_ends")
            cnt = float(per_rep(cn, "lanczos", t, "liberal_most").touches.sum()
                        + per_rep(cn, "denoise_lanczos", t, "liberal_most").touches.sum())
            floor, not_comp, wide = None, None, None
        else:
            v = {}
            for qq in ("hits_admissible_min", "hits_admissible_max", "touches_strict_fewest", "touches_liberal_most",
                       "strict_rate", "liberal_rate"):
                src = _den_rows(d, rule, pop, qq)
                if src is not None:
                    v[qq] = {"lanczos": src[0], "denoise_lanczos": src[1]}
            if len(v) < 6 or ep == "hit_admissible_set_min1_sensitivity":   # no weak >= 1 px admissible rows
                flag(f"{tag} source repetition rows available", False, True, False)
                continue
            if hit:
                L = v["hits_admissible_min"]["denoise_lanczos"] - v["hits_admissible_max"]["lanczos"]
                U = v["hits_admissible_max"]["denoise_lanczos"] - v["hits_admissible_min"]["lanczos"]
                cnt = float(v["hits_admissible_max"]["lanczos"].sum() + v["hits_admissible_max"]["denoise_lanczos"].sum())
                floor = int((v["hits_admissible_min"]["lanczos"] == 0).sum())
                not_comp = (_rate_outside(v["strict_rate"]["lanczos"], v["liberal_rate"]["lanczos"], t)
                            | _rate_outside(v["strict_rate"]["denoise_lanczos"], v["liberal_rate"]["denoise_lanczos"], t))
            else:
                L = v["touches_strict_fewest"]["denoise_lanczos"] - v["touches_liberal_most"]["lanczos"]
                U = v["touches_liberal_most"]["denoise_lanczos"] - v["touches_strict_fewest"]["lanczos"]
                cnt = float(v["touches_liberal_most"]["lanczos"].sum() + v["touches_liberal_most"]["denoise_lanczos"].sum())
                floor, not_comp = None, None
            wide = None
        for i, rep in enumerate(REPS):
            chk(f"{tag} L r{rep}", L[i], r[f"L_r{rep:02d}"], 0)
            chk(f"{tag} U r{rep}", U[i], r[f"U_r{rep:02d}"], 0)
        mL, lL, uL = t95(L)
        mU, lU, uU = t95(U)
        for c, val in (("mean_L", mL), ("lower95_L", lL), ("upper95_L", uL), ("mean_U", mU), ("lower95_U", lU),
                       ("upper95_U", uU)):
            chk(f"{tag} {c}", val, r[c], 1e-9)
        chk(f"{tag} reps_U_lt_0", int((U < 0).sum()), r.reps_U_lt_0, 0)
        chk(f"{tag} reps_L_gt_0", int((L > 0).sum()), r.reps_L_gt_0, 0)
        for c, arr in (("zero_variance_L", L), ("zero_variance_U", U)):
            zv = bool(np.std(arr) == 0)
            flag(f"{tag} {c}", zv, r[c], str(zv) == str(r[c]))
        chk(f"{tag} count_sum_both_arms", cnt, r.count_sum_both_arms, 0)
        rare = bool(cnt < 10)
        flag(f"{tag} rare (counts both arms < 10)", rare, r.rare, str(rare) == str(r.rare))
        if floor is not None:
            chk(f"{tag} reference_floor_reps (Lanczos minimum hits 0)", floor, r.reference_floor_reps, 0)
        if hit:
            chk(f"{tag} repetitions without an admissible cut", int(not_comp.sum()), r.reps_outside_tolerance, 0)
            want, _, _ = _bound_label(L, U, not bool(not_comp.any()))
            kind = "paired-bounds row: admissible-hit bounds; rate-comparability gate; rare-count flag"
        else:
            want, _, _ = _bound_label(L, U, None)
            kind = "paired-bounds row: touch bounds (plateau ends); rare-count flag"
        if wide is not None:
            chk(f"{tag} reps_wide_bracket", wide, r.reps_wide_bracket, 0)
        flag(f"{tag} single-schedule interval label = outcome", r.single_schedule_interval_label, r.outcome,
             str(r.single_schedule_interval_label) == str(r.outcome))
        rec = pd.Series({"rule": f"paired_bounds:{DEN_PB_CONTRAST}", "split": pop, "quantity": f"{ep}@{t:g}",
                         "outcome": r.outcome})
        record(rec, kind, want, f"lower95_L={lL:.6g}; upper95_U={uU:.6g}; count sum={int(cnt)}; rare={rare}",
               group="paired_bounds_rows")


# ------------------------------------------------------------------ deterministic Track A baselines
BASELINE_ARMS = ("nearest", "bilinear", "lanczos", "denoise_lanczos", "wiener", "sharpened", "naf_heuristic")


def d_track_a_baselines(A):
    """tab_track_a_baselines: every cell of track_a_baselines_common_rate.csv recomputed from the staged per-repetition
    count rows (strict level fewest end; liberal level most end) and localisation rows (admissible sets, >= 4 px)."""
    global DISPLAY
    DISPLAY = "tab_track_a_baselines"
    cr = A / "tables" / "common_rate"
    tb, cn, loc = read(cr / "track_a_baselines_common_rate.csv"), read(cr / "counts.csv"), read(cr / "localization.csv")
    flag("baseline rows: seven arms x two targets", len(tb), 14,
         len(tb) == 14 and set(tb.arm) == set(BASELINE_ARMS) and set(np.round(tb.target_rate.astype(float), 6)) == {3e-4, 1e-4})
    tru = lambda s: s.astype(str).str.lower().eq("true").to_numpy()      # noqa: E731
    for _, r in tb.iterrows():
        t, tag = float(r.target_rate), f"{r.arm} {float(r.target_rate):g}"
        sf, lm = per_rep(cn, r.arm, t, "strict_fewest"), per_rep(cn, r.arm, t, "liberal_most")
        lo = loc[(loc.arm == r.arm) & (loc.min_area == 4) & np.isclose(loc.target.astype(float), t)
                 & loc.repetition.astype(str).isin(REPS_S)]
        lo = lo.set_index(lo.repetition.astype(str)).loc[REPS_S]
        sr, lr = sf.attained_nominal_rate.to_numpy(float), lm.attained_nominal_rate.to_numpy(float)
        eps = 1e-12 * t
        outw = lambda x: (x < 0.9 * t - eps) | (x > 1.1 * t + eps)          # noqa: E731
        no_adm = tru(lo.outside_tolerance)
        for col, v in (("repetitions", len(sf)), ("eligible_truths", sf.eligible_truths.astype(int).sum()),
                       ("strict_cut_hits_min4", sf.hits_min4.astype(int).sum()),
                       ("strict_cut_touches", sf.touches.astype(int).sum()),
                       ("admissible_hits_min4_min_sum", lo.hits_min.astype(int).sum()),
                       ("admissible_hits_min4_max_sum", lo.hits_max.astype(int).sum()),
                       ("reps_no_admissible_cut", int(no_adm.sum())),
                       ("reps_strict_cut_outside_window", int(outw(sr).sum())),
                       ("reps_liberal_cut_outside_window", int(outw(lr).sum())),
                       ("reps_strict_cut_zero_rate", int(tru(sf.zero_rate).sum())),
                       ("reps_wide_bracket", int(tru(lo.wide).sum()))):
            chk(f"{tag} {col}", v, r[col], 0)
        for col, v in (("attained_strict_rate_mean", sr.mean()), ("attained_strict_rate_min", sr.min()),
                       ("attained_strict_rate_max", sr.max()), ("attained_liberal_rate_mean", lr.mean()),
                       ("attained_liberal_rate_min", lr.min()), ("attained_liberal_rate_max", lr.max())):
            chk(f"{tag} {col}", v, r[col], 1e-15)
        flag(f"{tag} bracket flag agrees between count and localisation rows", tru(sf.outside_tolerance).tolist(),
             no_adm.tolist(), bool((tru(sf.outside_tolerance) == no_adm).all()))
        flag(f"{tag} strict-cut hits lie in the admissible range", int(sf.hits_min4.sum()),
             f"[{r.admissible_hits_min4_min_sum}, {r.admissible_hits_min4_max_sum}]",
             bool(((lo.hits_min.to_numpy() <= sf.hits_min4.to_numpy()) & (sf.hits_min4.to_numpy() <= lo.hits_max.to_numpy())).all()))
        comp = bool(no_adm.sum() == 0)
        flag(f"{tag} comparable_all_reps", comp, r.comparable_all_reps, str(comp) == str(r.comparable_all_reps))
        sup = (f"admissible cut in {10 - int(no_adm.sum())} of 10 repetitions; strict cut within +-10% of target in "
               f"{10 - int(outw(sr).sum())} of 10; liberal cut within +-10% in {10 - int(outw(lr).sum())} of 10")
        flag(f"{tag} rate_support text", sup, r.rate_support, sup == r.rate_support)


# ------------------------------------------------------------------ external (Carinthia-S)

def d_external(A):
    global DISPLAY
    ex = A / "tables" / "external"
    pr = read(ex / "per_rep_endpoints.csv")
    DISPLAY = "tab_external"
    rows = read(ex / "external_primary_rows.csv")
    for _, r in rows.iterrows():
        p = pr[(pr.arm == r.arm) & (pr.path == r.path) & (pr.population == "primary")]
        chk(f"{r.arm} {r.path} policies", len(p), r.n_policies, 0)
        chk(f"{r.arm} feasible policies", p["feasible_4p5e-4"].sum(), r["feasible_at_4.5e-4"], 0)
        for c in [c[:-5] for c in rows.columns if c.endswith("_mean")]:
            x = p[c].astype(float)
            chk(f"{r.arm} {c} mean", x.mean(), r[f"{c}_mean"], 1e-12)
            chk(f"{r.arm} {c} sd_pop", x.std(ddof=0), r[f"{c}_sd_pop"], 1e-12)
            chk(f"{r.arm} {c} min", x.min(), r[f"{c}_min"], 1e-15)
            chk(f"{r.arm} {c} max", x.max(), r[f"{c}_max"], 1e-15)
    den = read(ex / "endpoint_denominators.csv")
    p = pr[pr.population == "primary"]
    for ep, col in (("global clean-region FPR", "n_global_fpr_fields"), ("mask-positive image recall", "n_positive_fields")):
        want = den[(den.endpoint == ep) & (den.membership == "primary")].fields.iloc[0]
        flag(f"denominator {ep}: every policy row uses {want}", sorted(p[col].unique()), [want],
             set(p[col].unique()) == {want})
    flag("verified-clean fields: every policy row uses 226", sorted(p.n_verified_clean_fields.unique()), [226],
         set(p.n_verified_clean_fields.unique()) == {226})

    DISPLAY = "tab_external_populations"
    # every field and pixel count of the denominator table, recounted from the audited per-field list
    fl = read(A / "external_inputs" / "carinthia_s_fields.csv")
    on = lambda k: fl[k].astype(int) == 1                                              # noqa: E731
    dn = den.set_index(["endpoint", "membership"])
    want = {("global clean-region FPR", "primary"): (int(on("primary_global_fpr").sum()),
                                                     int(fl.loc[on("primary_global_fpr"), "clean256_px"].sum())),
            ("mask-positive image recall", "primary"): (int(on("primary_image_recall").sum()),
                                                        int(fl.loc[on("primary_image_recall"), "mask256_positive_px"].sum())),
            ("verified-clean crop calls and false alarms", "primary"):
                (int(on("primary_verified_clean_calls_alarms").sum()),
                 int(fl.loc[on("primary_verified_clean_calls_alarms"), "clean256_px"].sum())),
            ("global clean-region FPR", "legacy sensitivity"): (int(on("legacy_fpr").sum()), None),
            ("image recall (mask-only)", "legacy sensitivity"): (int(on("legacy_image_recall_mask_only").sum()), None),
            ("no-defect crop calls (class-only)", "legacy sensitivity"): (int(on("legacy_clean_calls_class_only").sum()),
                                                                          None)}
    for k in (1, 2, 3, 4, 5):
        want[(f"class-macro recall, class {k}", "primary")] = (
            int((pd.to_numeric(fl.primary_class_macro_class, errors="coerce") == k).sum()), None)
        want[(f"class-macro recall, class {k}", "legacy sensitivity")] = (
            int((pd.to_numeric(fl.legacy_class_macro_class, errors="coerce") == k).sum()), None)
    flag("populations: every denominator-table row recounted", len(want), len(den), len(want) == len(den))
    for k, (nf, npx) in want.items():
        if k not in dn.index:
            flag(f"populations {k[1]} {k[0]}: row present", "missing", "present", False)
            continue
        chk(f"populations {k[1]} {k[0]} fields", nf, dn.loc[k, "fields"], 0)
        if npx is not None:
            chk(f"populations {k[1]} {k[0]} pixels", npx, dn.loc[k, "pixels"], 0)
    ex1 = fl[fl.primary_role.astype(str).str.startswith("excluded")]
    flag("populations: one field excluded from the primary endpoints, source class 6",
         ex1.source_class.astype(int).tolist(), [6], ex1.source_class.astype(int).tolist() == [6])
    for k, v in ((("global clean-region FPR", "primary"), 4590), (("mask-positive image recall", "primary"), 4364),
                 (("verified-clean crop calls and false alarms", "primary"), 226)):
        chk(f"populations quoted {k[0]} {v}", dn.loc[k, "fields"], v, 0)
    chk("populations quoted FPR pixels 290,309,576", dn.loc[("global clean-region FPR", "primary"), "pixels"],
        290309576, 0)
    chk("populations quoted recall pixels 7,778,722", dn.loc[("mask-positive image recall", "primary"), "pixels"],
        7778722, 0)
    for k, v in zip((1, 2, 3, 4, 5), (55, 8, 4008, 289, 4)):
        chk(f"populations quoted class {k} {v}", dn.loc[(f"class-macro recall, class {k}", "primary"), "fields"], v, 0)

    DISPLAY = "tab_external_score_paths"
    c = read(ex / "deeplabv3_path_contrasts.csv")
    dl = pr[(pr.arm == "deeplabv3") & (pr.population == "primary")]
    pop_label = "primary ({:,} / {:,} / {:,})".format(*(int(dn.loc[(k, "primary"), "fields"]) for k in (
        "global clean-region FPR", "mask-positive image recall", "verified-clean crop calls and false alarms")))
    for _, r in c.iterrows():
        a, b = r.contrast.split()[1], r.contrast.split()[3]
        x = dl[dl.path == a].set_index("repetition")[r.metric] - dl[dl.path == b].set_index("repetition")[r.metric]
        m, lo, hi = t95(x)
        chk(f"{r.contrast} {r.metric} mean", m, r["mean"], 1e-12)
        # limits checked on every row; a zero-variance row has the degenerate interval [mean, mean]
        chk(f"{r.contrast} {r.metric} ci95_low", lo, r.ci95_low, 1e-12)
        chk(f"{r.contrast} {r.metric} ci95_high", hi, r.ci95_high, 1e-12)
        chk(f"{r.contrast} {r.metric} n_negative", (x < 0).sum(), r.n_negative, 0)
        chk(f"{r.contrast} {r.metric} n_positive", (x > 0).sum(), r.n_positive, 0)
        chk(f"{r.contrast} {r.metric} n_zero", (x == 0).sum(), r.n_zero, 0)
        flag(f"{r.contrast} {r.metric} population label carries the primary field counts", r.population, pop_label,
             r.population == pop_label)

    DISPLAY = "tab_external_legacy"
    lg = read(ex / "per_rep_legacy_membership.csv")
    rows = read(ex / "legacy_membership_rows.csv")
    for _, r in rows.iterrows():
        p = lg[(lg.arm == r.arm) & (lg.path == r.path)]
        chk(f"{r.arm} {r.path} repetitions", len(p), r.n_repetitions, 0)
        chk(f"{r.arm} {r.path} feasible", p["feasible_4p5e-4"].sum(), r.feasible_count, 0)
        for c in [c[:-5] for c in rows.columns if c.endswith("_mean")]:
            chk(f"{r.arm} {r.path} {c} mean", p[c].mean(), r[f"{c}_mean"], 1e-12)
            chk(f"{r.arm} {r.path} {c} sd_pop", p[c].std(ddof=0), r[f"{c}_sd_pop"], 1e-12)


# ------------------------------------------------------------------ Track B archived detectors (supplement)

def d_track_b(A):
    global DISPLAY
    tb, cr = A / "tables" / "track_b", A / "tables" / "common_rate"
    cn = pd.concat([read(cr / "counts.csv"), read(tb / "trackb_counts.csv")], ignore_index=True)
    loc = pd.concat([read(cr / "localization.csv"), read(tb / "trackb_localization.csv")], ignore_index=True)
    DISPLAY = "tab_track_b_archived"
    t8 = read(tb / "t8_track_b_common_rate.csv")
    is_true = lambda s: s.astype(str) == "True"                                       # noqa: E731
    for _, r in t8.iterrows():
        t = float(r.target_rate)
        p = per_rep(cn, r.arm, t, "strict_fewest")
        a = f"{r.arm} {t:g}"
        flag(f"{a} cut", r.cut, "strict_fewest", r.cut == "strict_fewest")
        chk(f"{a} repetitions", len(p), r.n_repetitions, 0)
        chk(f"{a} hits (strict cut) = sum", p.hits_min4.sum(), r.individual_defect_hits_one_to_one_min4, 0)
        chk(f"{a} hits >=1 px (strict cut) = sum", p.hits_min1.sum(),
            r.individual_defect_hits_one_to_one_min1_sensitivity, 0)
        chk(f"{a} touches (strict cut) = sum", p.touches.sum(), r.mask_touches, 0)
        chk(f"{a} eligible truths = sum", p.eligible_truths.sum(), r.eligible_truths, 0)
        chk(f"{a} mean attained rate", p.attained_nominal_rate.mean(), r.attained_nominal_rate_mean, 1e-15)
        lr = loc[(loc.arm == r.arm) & (loc.min_area == 4) & np.isclose(loc.target.astype(float), t)
                 & loc.repetition.astype(str).isin(REPS_S)]
        chk(f"{a} localisation repetitions", len(lr), 10, 0)
        chk(f"{a} admissible hit minimum = sum", lr.hits_min.sum(), r.admissible_hits_min4_min, 0)
        chk(f"{a} admissible hit maximum = sum", lr.hits_max.sum(), r.admissible_hits_min4_max, 0)
        inside = bool(lr.hits_min.sum() <= p.hits_min4.sum() <= lr.hits_max.sum())
        flag(f"{a} strict-cut hits inside the summed admissible range", inside,
             r.strict_cut_hits_inside_admissible_range, str(inside) == str(r.strict_cut_hits_inside_admissible_range))
        # rate-comparability columns: empty cuts, no attainable cut within +-10%, strict cut outside +-10%, wide bracket
        rate = p.attained_nominal_rate.astype(float)
        strict_out = int((~((0.9 * t * (1 - 1e-12) <= rate) & (rate <= 1.1 * t * (1 + 1e-12)))).sum())
        chk(f"{a} repetitions with an empty strict cut (zero rate)", int(is_true(p.zero_rate).sum()),
            r.reps_zero_rate_empty_cut, 0)
        chk(f"{a} repetitions with no attainable cut within +-10%", int(is_true(p.outside_tolerance).sum()),
            r.reps_no_attainable_cut_in_tolerance, 0)
        chk(f"{a} repetitions whose strict-cut rate is outside +-10%", strict_out,
            r.reps_strict_cut_rate_outside_tolerance, 0)
        chk(f"{a} repetitions with a wide bracket", int(is_true(p.wide).sum()), r.reps_wide_bracket, 0)
        label = ("at comparable attained rates (every strict cut within +-10%)" if strict_out == 0
                 else "strict-cut counts; not at a comparable rate")
        flag(f"{a} rate-comparability label", label, r.strict_cut_counts_status, label == r.strict_cut_counts_status)
        # false components and crop calls
        nnom, ncl = int(p.n_nominal_fields.sum()), int(p.n_clean_fields.sum())
        fa_nom, fa_cl = int(p.fa_nominal_min4.sum()), int(p.fa_clean_min4.sum())
        chk(f"{a} nominal fields = sum", nnom, r.nominal_fields, 0)
        chk(f"{a} clean fields = sum", ncl, r.clean_fields, 0)
        chk(f"{a} false components >=4 px, nominal fields = sum", fa_nom,
            r.qualifying_false_components_min4_nominal_fields, 0)
        chk(f"{a} false components >=4 px per nominal field", fa_nom / nnom,
            r.qualifying_false_components_min4_per_nominal_field, 1e-15)
        chk(f"{a} false components >=4 px, clean fields = sum", fa_cl,
            r.qualifying_false_components_min4_clean_fields, 0)
        chk(f"{a} false components >=4 px per clean field", fa_cl / ncl,
            r.qualifying_false_components_min4_per_clean_field, 1e-15)
        chk(f"{a} false components >=4 px per field, composite mean of repetitions",
            p.fa_per_field_composite_min4.astype(float).mean(),
            r.qualifying_false_components_min4_per_field_composite_mean, 1e-15)
        chk(f"{a} crop calls on clean fields = sum", int(p.crop_calls.sum()),
            r.crop_calls_clean_fields_any_positive_pixel, 0)
    # values quoted in the text (ASPP rate comparability)
    q = t8.set_index(["arm", t8.target_rate.astype(float).round(6)])
    for tgt, no_cut, out, empty in ((3e-4, 3, 5, 2), (1e-4, 8, 8, 4)):
        s = q.loc[("aspp_lr", round(tgt, 6))]
        chk(f"aspp_lr {tgt:g} quoted repetitions with no attainable cut in tolerance {no_cut}",
            s.reps_no_attainable_cut_in_tolerance, no_cut, 0)
        chk(f"aspp_lr {tgt:g} quoted strict cuts outside tolerance {out}", s.reps_strict_cut_rate_outside_tolerance, out, 0)
        chk(f"aspp_lr {tgt:g} quoted empty strict cuts {empty}", s.reps_zero_rate_empty_cut, empty, 0)
    for arm, h, tc in (("bicubic_reference", 15, 238), ("deeplabv3", 198, 225), ("unet_lr", 62, 92), ("aspp_lr", 68, 85)):
        s = q.loc[(arm, 3e-4)]
        chk(f"{arm} 3e-4 quoted hits {h}", s.individual_defect_hits_one_to_one_min4, h, 0)
        chk(f"{arm} 3e-4 quoted touches {tc}", s.mask_touches, tc, 0)
    DISPLAY = "tab_track_b_contrasts"
    pb = read(tb / "trackb_paired_bounds.csv")
    c8 = read(tb / "t8_track_b_contrasts.csv")
    for _, r in c8.iterrows():
        t = float(r.target_rate)
        a = f"{r.arm}-{r.reference_arm} {r.target_rate} {r.endpoint}"
        s = pb[(pb.arm == r.arm) & (pb.reference_arm == r.reference_arm) & np.isclose(pb.target.astype(float), t)
               & (pb.endpoint == r.endpoint)]
        if len(s) != 1:
            flag(f"{a} per-repetition row unique", len(s), 1, False)
            continue
        s = s.iloc[0]
        L = np.array([s[f"L_r{x:02d}"] for x in REPS], float)
        U = np.array([s[f"U_r{x:02d}"] for x in REPS], float)
        # the per-repetition bounds themselves, from the per-repetition localisation and count rows of both arms
        if r.endpoint == "touch_plateau_ends":
            Lr, Ur = recount_LU(loc, cn, r.arm, r.reference_arm, t, "touch_plateau_ends")
        else:
            ma = 1 if r.endpoint == "hit_admissible_set_min1_sensitivity" else 4

            def lrows(arm_):
                d = loc[(loc.arm == arm_) & (loc.min_area == ma) & np.isclose(loc.target.astype(float), t)
                        & loc.repetition.astype(str).isin(REPS_S)]
                return d.set_index(d.repetition.astype(str)).loc[REPS_S]
            le, re_ = lrows(r.arm), lrows(r.reference_arm)
            Lr = (le.hits_min - re_.hits_max).to_numpy(float)
            Ur = (le.hits_max - re_.hits_min).to_numpy(float)
        chk(f"{a} per-repetition L recomputed from the localisation rows (max abs diff)",
            float(np.max(np.abs(Lr - L))), 0.0, 0)
        chk(f"{a} per-repetition U recomputed from the localisation rows (max abs diff)",
            float(np.max(np.abs(Ur - U))), 0.0, 0)
        chk(f"{a} repetitions", len(L), r.n_repetitions, 0)
        mL, lL, uL = t95(L)
        mU, lU, uU = t95(U)
        for c, v in (("mean_L", mL), ("lower95_L", lL), ("upper95_L", uL), ("mean_U", mU), ("lower95_U", lU),
                     ("upper95_U", uU)):
            if not (np.isnan(v) and pd.isna(r[c])):
                chk(f"{a} {c}", v, r[c], 1e-9)
        chk(f"{a} reps_L_gt_0", (L > 0).sum(), r.reps_L_gt_0, 0)
        chk(f"{a} reps_U_lt_0", (U < 0).sum(), r.reps_U_lt_0, 0)
        # repetitions in which either compared arm has no attainable cut within +-10% of the target
        out = (per_rep(cn, r.arm, t, "strict_fewest").outside_tolerance.astype(str).eq("True").to_numpy()
               | per_rep(cn, r.reference_arm, t, "strict_fewest").outside_tolerance.astype(str).eq("True").to_numpy())
        chk(f"{a} repetitions with no attainable cut in tolerance (either arm)", int(out.sum()),
            r.reps_no_attainable_cut_in_tolerance, 0)
        chk(f"{a} repetitions outside tolerance = per-repetition bounds row", int(out.sum()), s.reps_outside_tolerance, 0)
        # label, by the frozen rule: hits are unresolved_rate_not_comparable if any compared arm is outside the
        # tolerance in any repetition; otherwise fewer if upper 95% limit of mean U < 0, more if lower 95% limit of
        # mean L > 0, else unresolved (touches: the last three only)
        if r.endpoint != "touch_plateau_ends" and out.any():
            label = "unresolved_rate_not_comparable"
        elif uU < 0:
            label = "fewer"
        elif lL > 0:
            label = "more"
        else:
            label = "unresolved"
        flag(f"{a} label recomputed by the frozen rule", label, r.label, label == r.label == s.outcome)
        flag(f"{a} status = per-repetition bounds row", r.status, s.status, r.status == s.status)
    DISPLAY = "tab_track_b_frozen_policy"
    fp = pd.concat([read(A / "tables" / "frozen_policy" / "frozen_policy_by_repetition.csv"),
                    read(tb / "trackb_frozen_policy_by_repetition.csv")], ignore_index=True)
    f8 = read(tb / "t8_track_b_frozen_policy.csv")
    for _, r in f8.iterrows():
        p = fp[fp.arm == r.arm]
        flag(f"{r.arm} one frozen-policy row per repetition", sorted(p.repetition.astype(int)), list(REPS),
             sorted(p.repetition.astype(int)) == list(REPS))
        chk(f"{r.arm} repetitions", len(p), r.n_repetitions, 0)
        chk(f"{r.arm} nominal-test FPR mean", p.test_fpr.mean(), r.nominal_test_fpr_mean, 1e-15)
        chk(f"{r.arm} nominal-test FPR population SD", p.test_fpr.std(ddof=0), r.nominal_test_fpr_sd_pop, 1e-15)
        chk(f"{r.arm} held-out feasible repetitions", int((p.test_fpr <= 4.5e-4).sum()),
            r["heldout_feasible_reps_nominal_fpr_le_4.5e-4"], 0)
        chk(f"{r.arm} selection fallbacks", int(p.selection_fallback.astype(str).eq("True").sum()),
            r.selection_fallback_reps, 0)
        chk(f"{r.arm} clean-test FPR mean", p.clean_test_fpr.mean(), r.clean_test_fpr_mean, 1e-15)
        chk(f"{r.arm} hits = sum", int(p.test_hits_min4.sum()), r.individual_defect_hits_one_to_one_min4, 0)
        chk(f"{r.arm} touches = sum", int(p.test_touches.sum()), r.mask_touches, 0)
        chk(f"{r.arm} eligible truths = sum", int(p.test_eligible_truths.sum()), r.eligible_truths, 0)
        # crop calls: the frozen-policy count rows of the same repetitions (any positive pixel on a clean field)
        q = cn[(cn.arm == r.arm) & (cn.cut == "frozen_policy") & cn.repetition.astype(str).isin(REPS_S)]
        chk(f"{r.arm} frozen-policy count rows", len(q), 10, 0)
        chk(f"{r.arm} crop calls = sum of the frozen-policy count rows", int(q.crop_calls.sum()),
            r.crop_calls_clean_fields_any_positive_pixel, 0)
        chk(f"{r.arm} count-row hits = by-repetition hits", int(q.hits_min4.sum()), int(p.test_hits_min4.sum()), 0)
        chk(f"{r.arm} count-row touches = by-repetition touches", int(q.touches.sum()), int(p.test_touches.sum()), 0)
        flag(f"{r.arm} comparability label", r.comparable_with_common_rate_rows,
             "no (frozen-policy transfer; attained rates differ)",
             r.comparable_with_common_rate_rows == "no (frozen-policy transfer; attained rates differ)")
    DISPLAY = "tab_padim_one_repetition"
    # One repetition: every cell is matched to its own rule and cut in the one-repetition record, the per-field
    # clean-field record and the repetition-7 count rows (no interval, no pooling).
    pj = json.loads((tb / "padim_one_repetition.json").read_text(encoding="utf-8"))
    pcf = json.loads((tb / "padim_clean_fields.json").read_text(encoding="utf-8"))
    p8 = read(tb / "t8_padim_one_repetition.csv")
    pc = cn[(cn.arm == "padim_hr_grid") & (cn.repetition.astype(str) == "7")]
    bc = cn[(cn.arm == "bicubic_reference") & (cn.repetition.astype(str) == "7") & (cn.cut == "strict_fewest")]
    flag("padim table: one frozen-policy row and one row per target", sorted(p8.rule.tolist()),
         ["common_rate_strict_fewest"] * 2 + ["frozen_policy"],
         sorted(p8.rule.tolist()) == ["common_rate_strict_fewest"] * 2 + ["frozen_policy"])
    flag("padim rows: arm", sorted(p8.arm.unique()), ["padim_hr_grid"], list(p8.arm.unique()) == ["padim_hr_grid"])
    flag("padim records: repetition 7, one repetition", (pj["repetition"], pj["n_repetitions"], pcf["repetition"]),
         (7, 1, 7), pj["repetition"] == 7 and pj["n_repetitions"] == 1 and pcf["repetition"] == 7)
    for _, r in p8.iterrows():
        flag(f"padim {r.rule} {r.target_rate}: one repetition, no interval", (r.n_repetitions, r.interval),
             (1, "none (one repetition)"), r.n_repetitions == 1 and r.interval == "none (one repetition)")
        if r.rule == "frozen_policy":
            fp = pj["frozen_policy"]
            row = pc[pc.cut == "frozen_policy"]
            flag("padim frozen policy: one repetition-7 count row", len(row), 1, len(row) == 1)
            row = row.iloc[0]
            for col, want in (("attained_nominal_rate", fp["test_fpr"]), ("eligible_truths", fp["test_eligible_truths"]),
                              ("individual_defect_hits_one_to_one_min4", fp["test_hits_min4"]),
                              ("mask_touches", fp["test_touches"]), ("clean_fields", fp["clean_test_fields"]),
                              ("crop_calls_clean_fields_any_positive_pixel", row.crop_calls),
                              ("qualifying_false_components_min4_clean_fields", fp["clean_test_false_alarms_min4"]),
                              ("qualifying_false_components_min4_nominal_fields", fp["test_false_alarms_min4"]),
                              ("clean_field_fpr", fp["clean_test_fpr"])):
                chk(f"padim frozen policy {col}", r[col], want, 1e-15)
            for col, key in (("hits_min4", "test_hits_min4"), ("touches", "test_touches"),
                             ("fa_clean_min4", "clean_test_false_alarms_min4"), ("fa_nominal_min4", "test_false_alarms_min4")):
                chk(f"padim frozen policy count row {col} = record", row[col], fp[key], 0)
            flag("padim frozen policy: qualifying clean-field count left empty (not recounted for this rule)",
                 r.clean_fields_with_qualifying_component_min4, "empty", pd.isna(r.clean_fields_with_qualifying_component_min4))
            continue
        t = float(r.target_rate)
        key = "3e-04" if np.isclose(t, 3e-4) else "1e-04"
        cr = pj["common_rate"][key]
        c, b = cr["cuts"]["strict_fewest"], cr["bicubic_r7_cuts_strict_fewest"]
        adm, badm = cr["admissible_min4"], cr["bicubic_r7_admissible_min4"]
        di = pj["vs_bicubic_r7_integers"]
        f = pcf["targets"][key]["strict_fewest"]
        a = f"padim {key} strict cut"
        for col, want in (("attained_nominal_rate", c["attained_rate"]), ("eligible_truths", c["eligible_truths"]),
                          ("individual_defect_hits_one_to_one_min4", c["hits_min4"]), ("mask_touches", c["touches"]),
                          ("clean_fields", c["n_clean_fields"]), ("crop_calls_clean_fields_any_positive_pixel", c["crop_calls"]),
                          ("qualifying_false_components_min4_clean_fields", c["fa_clean_min4"]),
                          ("qualifying_false_components_min4_nominal_fields", c["fa_nominal_min4"]),
                          ("clean_field_fpr", c["clean_field_fpr"]),
                          ("bicubic_same_rep_hits_min4", b["hits_min4"]), ("bicubic_same_rep_touches", b["touches"])):
            chk(f"{a} {col}", r[col], want, 1e-15)
        flag(f"{a} outside_tolerance", r.outside_tolerance, cr["bracket"]["outside_tolerance"],
             str(r.outside_tolerance) == str(cr["bracket"]["outside_tolerance"]))
        # the same cut in the repetition-7 count rows (PaDiM and bicubic)
        row = pc[(pc.cut == "strict_fewest") & np.isclose(pc.target.astype(float), t)]
        brow = bc[np.isclose(bc.target.astype(float), t)]
        flag(f"{a}: one PaDiM and one bicubic repetition-7 count row", (len(row), len(brow)), (1, 1),
             len(row) == 1 and len(brow) == 1)
        if len(row) == 1 and len(brow) == 1:
            row, brow = row.iloc[0], brow.iloc[0]
            chk(f"{a} count row tau = record tau", row.tau_native, c["tau"], 0)
            for col, k in (("hits_min4", "hits_min4"), ("touches", "touches"), ("crop_calls", "crop_calls"),
                           ("fa_clean_min4", "fa_clean_min4"), ("fa_nominal_min4", "fa_nominal_min4")):
                chk(f"{a} count row {col} = record", row[col], c[k], 0)
            # the CSV and JSON records print this threshold with different final digits (one unit in the last place)
            chk(f"{a} bicubic repetition 7 tau = common-rate row", brow.tau_native, b["tau"], 1e-15)
            chk(f"{a} bicubic repetition 7 hits = common-rate row", brow.hits_min4, b["hits_min4"], 0)
            chk(f"{a} bicubic repetition 7 touches = common-rate row", brow.touches, b["touches"], 0)
        # clean fields with a qualifying (>= 4 px) false component, recounted from the per-field record of this cut
        pf, px = f["per_field_fa_min4"], f["per_field_positive_px"]
        chk(f"{a} per-field record cut = record tau", f["tau"], c["tau"], 0)
        chk(f"{a} per-field record covers the clean fields", len(pf), c["n_clean_fields"], 0)
        chk(f"{a} clean fields with a qualifying component, recounted", sum(v > 0 for v in pf.values()),
            r.clean_fields_with_qualifying_component_min4, 0)
        chk(f"{a} clean fields with a qualifying component = per-field record", f["fields_with_component_alarm_min4"],
            r.clean_fields_with_qualifying_component_min4, 0)
        chk(f"{a} false components on clean fields, recounted", sum(pf.values()), r.qualifying_false_components_min4_clean_fields, 0)
        chk(f"{a} crop calls, recounted from positive pixels", sum(v > 0 for v in px.values()),
            r.crop_calls_clean_fields_any_positive_pixel, 0)
        # differences from bicubic in the same repetition
        hL, hU = adm["hits_min"] - badm["hits_max"], adm["hits_max"] - badm["hits_min"]
        dh, dt = di[f"hit_admissible_set_min4_{key}"], di[f"touch_plateau_ends_{key}"]
        flag(f"{a} hit difference L/U recomputed from the admissible ranges", f"{hL}/{hU}", r.diff_vs_bicubic_hits_L_U,
             f"{hL}/{hU}" == r.diff_vs_bicubic_hits_L_U == f"{dh['L']}/{dh['U']}")
        td = c["touches"] - b["touches"]
        flag(f"{a} touch difference L/U (strict cuts)", f"{td}/{td}", r.diff_vs_bicubic_touches_L_U,
             f"{td}/{td}" == r.diff_vs_bicubic_touches_L_U == f"{dt['L']}/{dt['U']}")
    # values quoted in the text
    s3 = p8[(p8.rule == "common_rate_strict_fewest") & np.isclose(p8.target_rate.astype(float), 3e-4)].iloc[0]
    s1 = p8[(p8.rule == "common_rate_strict_fewest") & np.isclose(p8.target_rate.astype(float), 1e-4)].iloc[0]
    for name, got, want in (("3e-4 hits 5", s3.individual_defect_hits_one_to_one_min4, 5), ("3e-4 touches 20", s3.mask_touches, 20),
                            ("3e-4 bicubic hits 2", s3.bicubic_same_rep_hits_min4, 2),
                            ("3e-4 bicubic touches 24", s3.bicubic_same_rep_touches, 24),
                            ("3e-4 clean fields with a qualifying component 17", s3.clean_fields_with_qualifying_component_min4, 17),
                            ("1e-4 clean fields with a qualifying component 14", s1.clean_fields_with_qualifying_component_min4, 14)):
        chk(f"padim quoted {name}", got, want, 0)


# ------------------------------------------------------------------ second detector (supplement)

def d_second_detector(A):
    """Supplement tables of the second detector: strict-cut counts and false alarms (not at comparable rates),
    the equal-rate decisions, and the frozen-policy transfer table."""
    global DISPLAY
    sd = A / "tables" / "second_detector"
    DISPLAY = "tab_second_detector"
    cn, loc = read(sd / "det2_counts.csv"), read(sd / "det2_localization.csv")
    fr, pb = read(sd / "det2_alarms_froc.csv"), read(sd / "det2_paired_bounds.csv")
    quoted = {"bicubic_reference": (136, 173, 4), "sr_lite": (96, 116, 3), "sr_lite_long": (112, 138, 1),
              "naf_refit": (102, 137, 1), "naf_refit_long": (111, 139, 2), "true_hr": (353, 367, 1),
              "nearest": (136, 173, 3), "bilinear": (136, 176, 2), "lanczos": (123, 154, 3),
              "denoise_lanczos": (132, 169, 2), "wiener": (0, 0, 10), "sharpened": (75, 91, 6),
              "naf_heuristic": (101, 121, 4), "sr_lite_repspecific": (17, 24, 2)}
    for arm, (h, tc, out) in quoted.items():
        reps = ["11", "13", "17"] if arm.endswith("repspecific") else REPS_S
        tot = "all_3_sum_counts_mean_rates" if len(reps) == 3 else "all_10_sum_counts_mean_rates"
        g = cn[(cn.arm == arm) & np.isclose(cn.target.astype(float), 3e-4) & (cn.cut == "strict_fewest")]
        p, s = g[g.repetition.astype(str).isin(reps)], g[g.repetition == tot].iloc[0]
        chk(f"{arm} repetitions", len(p), len(reps), 0)
        for col, q in (("hits_min4", h), ("touches", tc)):
            chk(f"{arm} strict-cut {col} = sum", p[col].sum(), s[col], 0)
            chk(f"{arm} quoted {col} {q}", s[col], q, 0)
        chk(f"{arm} eligible truths = 48 per repetition", s.eligible_truths, 48 * len(reps), 0)
        lr = loc[(loc.arm == arm) & (loc.min_area == 4) & np.isclose(loc.target.astype(float), 3e-4)
                 & loc.repetition.astype(str).isin(reps)]
        chk(f"{arm} quoted repetitions outside the window {out}",
            int(lr.outside_tolerance.astype(str).eq("True").sum()), out, 0)
    for arm, q in (("bicubic_reference", (0.835, 0.379, 1.062)), ("sr_lite", (0.803, 0.217, 1.096)),
                   ("sr_lite_long", (0.776, 0.163, 1.083)), ("naf_refit", (0.806, 0.117, 1.150)),
                   ("naf_refit_long", (0.700, 0.212, 0.944)), ("true_hr", (0.746, 0.175, 1.031))):
        g = fr[(fr.arm == arm) & np.isclose(fr.curve_target.astype(float), 3e-4)]
        m, p = g[g.repetition.astype(str) == "mean_of_10"].iloc[0], g[g.repetition.astype(str).isin(REPS_S)]
        for col, v in zip(("fa_per_field_composite_min4", "fa_per_clean_field_min4", "fa_per_nominal_field_min4"), q):
            chk(f"{arm} {col} = mean of repetitions", p[col].mean(), m[col], 1e-12)
            chk(f"{arm} {col} quoted {v}", round(float(m[col]), 3), v, 0)
    for meth in ("sr_lite", "naf_refit"):
        for t in (3e-4, 1e-4):
            two = pb[(pb.status == "confirmatory_two_schedule_decision") & (pb.method == meth)
                     & np.isclose(pb.target.astype(float), t) & (pb.endpoint == "hit_admissible_set_min4")].iloc[0]
            flag(f"second detector {meth} {t:g} decision", two.outcome, "unresolved_rate_not_comparable",
                 two.outcome == "unresolved_rate_not_comparable")
            for s, arm in (("submitted", meth), ("longer", meth + "_long")):
                one = pb[(pb.learned_arm == arm) & (pb.status == "confirmatory") & np.isclose(pb.target.astype(float), t)
                         & (pb.endpoint == "hit_admissible_set_min4") & (pb.population == "nominal")].iloc[0]
                U = np.array([one[f"U_r{x:02d}"] for x in REPS], float)
                chk(f"second detector {arm} {t:g} upper95_U recomputed", t95(U)[2], one.upper95_U, 1e-9)
                chk(f"second detector {arm} {t:g} two-schedule upper95_U_{s}", one.upper95_U,
                    two[f"upper95_U_{s}"], 1e-12)
                lr = loc[(loc.arm.isin([arm, "bicubic_reference"])) & (loc.min_area == 4)
                         & np.isclose(loc.target.astype(float), t) & loc.repetition.astype(str).isin(REPS_S)]
                out = lr.groupby(lr.repetition.astype(str)).outside_tolerance.apply(
                    lambda x: x.astype(str).eq("True").any())
                flag(f"second detector {arm} {t:g} some repetition outside the window (rate not comparable)",
                     int(out.sum()), "> 0", int(out.sum()) > 0)
    DISPLAY = "tab_second_detector_frozen_policy"
    by = read(sd / "det2_frozen_policy_by_repetition.csv")
    agg = json.loads((sd / "det2_frozen_policy_aggregate.json").read_text(encoding="utf-8"))
    agg = agg.get("arms", agg)
    for arm, sel, hm in (("bicubic_reference", 6, 26.1), ("sr_lite", 6, 17.7), ("sr_lite_long", 9, 16.3),
                         ("naf_refit", 9, 14.9), ("naf_refit_long", 9, 17.5), ("true_hr", 9, 39.4)):
        p = by[by.arm == arm]
        chk(f"{arm} repetitions", len(p), 10, 0)
        chk(f"{arm} held-out feasible (FPR <= 4.5e-4) = 0", int((p.test_fpr <= 4.5e-4).sum()), 0, 0)
        chk(f"{arm} test_feasible flags = aggregate", int(p.test_feasible.astype(str).eq("True").sum()),
            agg[arm]["test_feasible"], 0)
        chk(f"{arm} selected without fallback quoted {sel}", int(p.selection_feasible.astype(str).eq("True").sum()), sel, 0)
        chk(f"{arm} mean hits of 48 quoted {hm}", round(p.test_hits_min4.mean(), 1), hm, 0)
    for arm, lo, hi in (("bicubic_reference", 9.34e-4, 3.68e-2), ("sr_lite", 9.08e-4, 3.33e-2),
                        ("true_hr", 2.12e-3, 3.33e-2)):
        p = by[by.arm == arm]
        chk(f"{arm} held-out FPR minimum quoted {lo:.3g}", float(f"{p.test_fpr.min():.3g}"), lo, 0)
        chk(f"{arm} held-out FPR maximum quoted {hi:.3g}", float(f"{p.test_fpr.max():.3g}"), hi, 0)
    bic = by[by.arm == "bicubic_reference"].set_index("repetition").test_hits_min4
    for arm, q in (("sr_lite", (-8.4, -12.5, -4.3)), ("sr_lite_long", (-9.8, -13.2, -6.4)),
                   ("naf_refit", (-11.2, -15.0, -7.4)), ("naf_refit_long", (-8.6, -12.0, -5.2))):
        d = by[by.arm == arm].set_index("repetition").test_hits_min4 - bic
        for name, v, w in zip(("mean", "lower", "upper"), t95(d.loc[list(REPS)]), q):
            chk(f"{arm} - bicubic frozen-policy hits {name} quoted {w}", round(v, 1), w, 0)


# ------------------------------------------------------------------ pitch control, strata, alarms, fits (supplement)

PITCH_VERDICT_SETS = ("P", "S1", "S2", "S3", "MP")   # sets that carry a verdict; the other splits are descriptive
# smallest effect of interest per endpoint, as used by the pitch analysis
PITCH_SESOI = {"fpr": 1.0e-4, "false_alarms_min4": 0.5, "false_alarms_min1": 0.5, "hits": 0.10, "touches": 0.10}


def pitch_verdict_h1(lo, hi, s):
    """One-sided rule for the joint model's main pitch effect on the FPR (H1)."""
    if lo > 0:
        return "supported, below material size" if hi < s else "supported"
    if hi < s:
        return "contradicted, decrease" if hi < 0 else "contradicted"
    return "inconclusive"


def pitch_verdict_two(lo, hi, s):
    """Two-sided rule for every other effect; s is the smallest effect of interest of the endpoint."""
    if lo > 0 or hi < 0:
        lab = "nonzero, positive" if lo > 0 else "nonzero, negative"
        return lab + (", below material size" if (lo > -s and hi < s) else "")
    if lo > -s and hi < s:
        return "no material effect"
    return "inconclusive"


def d_pitch(A):
    global DISPLAY
    pt = A / "tables" / "pitch"
    DISPLAY = "tab_pitch_control"
    c, br = read(pt / "contrasts_T5.csv"), read(pt / "contrasts_by_repetition_T5.csv")
    br = br.set_index(["method", "set", "endpoint", "effect"]).sort_index()
    for _, r in c.iterrows():
        k = (r.method, r.set, r.endpoint, r.effect)
        v = br.loc[k]
        v = v.set_index(v.repetition.astype(str)).loc[REPS_S].value.to_numpy(float)
        m, lo, hi = t95(v)
        chk(f"{'|'.join(k)} mean", m, r["mean"], 1e-12)
        # limits checked on every row; a zero-variance row has the degenerate interval [mean, mean]
        chk(f"{'|'.join(k)} ci95_lo", lo, r.ci95_lo, 1e-12)
        chk(f"{'|'.join(k)} ci95_hi", hi, r.ci95_hi, 1e-12)
        chk(f"{'|'.join(k)} n_positive", (v > 0).sum(), r.n_positive, 0)
        chk(f"{'|'.join(k)} n_negative", (v < 0).sum(), r.n_negative, 0)
        chk(f"{'|'.join(k)} per-repetition columns", float(np.max(np.abs(v - r[[f"rep_{x}" for x in REPS]].to_numpy(float)))),
            0.0, 1e-15)
        nb = br.loc[k]
        nb = " ".join(str(int(x)) for x in nb.set_index(nb.repetition.astype(str)).loc[REPS_S].n_blocks)
        flag(f"{'|'.join(k)} blocks per repetition", nb, r.blocks_per_repetition, nb == r.blocks_per_repetition)
        chk(f"{'|'.join(k)} n_zero", (v == 0).sum(), r.n_zero, 0)
        chk(f"{'|'.join(k)} repetitions", len(v), r.n_repetitions, 0)
        # verdict by the frozen rule of the pitch analysis (staged limits, so a boundary case cannot flip)
        lo_, hi_ = float(r.ci95_lo), float(r.ci95_hi)
        if r.method == "true_hr" or r.set not in PITCH_VERDICT_SETS:
            want = None
        elif r.method == "joint" and r.endpoint == "fpr" and r.effect == "main_pitch":
            want = ("H1: " if r.set == "P" else "H1 rule: ") + pitch_verdict_h1(lo_, hi_, float(r.sesoi))
        else:
            want = pitch_verdict_two(lo_, hi_, float(r.sesoi))
        got = None if pd.isna(r.verdict) else r.verdict
        flag(f"{'|'.join(k)} verdict recomputed by the frozen rule", want, got, want == got)
        chk(f"{'|'.join(k)} smallest effect of interest", r.sesoi, PITCH_SESOI[r.endpoint], 0)
    # robustness flag of the primary set: the mean of either set without overlapping pairings has the opposite sign
    ck = c.set_index(["method", "set", "endpoint", "effect"])
    for _, r in c[c.set == "P"].iterrows():
        opp = []
        for alt in ("S1", "S2"):
            sa, sb = np.sign(r["mean"]), np.sign(ck.loc[(r.method, alt, r.endpoint, r.effect), "mean"])
            opp.append(bool(sa != 0 and sb != 0 and sa != sb))
        flag(f"{r.method}|P|{r.endpoint}|{r.effect} not robust to excluding overlapping pairings", any(opp),
             r.not_robust_to_excluding_overlapping_pairings,
             str(any(opp)) == str(r.not_robust_to_excluding_overlapping_pairings))
    # Requested subset R: chosen after the results were known and overlapping, so it is descriptive only. The staged
    # table holds estimates, 95% limits, sign counts and signs relative to P and S2, and no verdict; this check covers
    # exactly those columns. Its blocks-per-repetition column is not checked: the release holds no per-block rows.
    rs = read(pt / "contrasts_requested_subset_T5.csv")
    for col in ("label", "excludes_zero", "sesoi"):
        flag(f"requested subset carries no '{col}' column", col in rs.columns, False, col not in rs.columns)
    for _, r in rs.iterrows():
        v = r[[f"rep_{x}" for x in REPS]].to_numpy(float)
        m, lo, hi = t95(v)
        tag = f"requested subset {r.method}|{r.endpoint}|{r.effect}"
        chk(f"{tag} mean", m, r["mean"], 1e-12)
        # limits checked on every row, including the zero-variance rows (degenerate interval [mean, mean])
        chk(f"{tag} ci95_lo", lo, r.ci95_lo, 1e-12)
        chk(f"{tag} ci95_hi", hi, r.ci95_hi, 1e-12)
        chk(f"{tag} n_positive", (v > 0).sum(), r.n_positive, 0)
        chk(f"{tag} n_zero", (v == 0).sum(), r.n_zero, 0)
        chk(f"{tag} n_negative", (v < 0).sum(), r.n_negative, 0)
        chk(f"{tag} repetitions", len(v), r.n_repetitions, 0)
        flag(f"{tag} set", r.set, "R", r.set == "R")
        for alt, col in (("P", "sign_vs_P"), ("S2", "sign_vs_S2")):
            sa, sb = np.sign(r["mean"]), np.sign(ck.loc[(r.method, alt, r.endpoint, r.effect), "mean"])
            rel = "same" if sa == sb else ("opposite" if sa * sb < 0 else "one is zero")
            flag(f"{tag} {col}", rel, r[col], rel == r[col])
    j = c[(c.method == "joint") & (c.set == "P") & (c.endpoint == "fpr") & (c.effect == "main_pitch")].iloc[0]
    chk("joint P FPR main pitch effect quoted 1.10e-3", round(float(j["mean"]) * 1e3, 2), 1.10, 0)


# Strata are recomputed from the per-component rows (components.csv.gz: one row per eligible truth, repetition,
# detector, arm and decision setting) with the rules of the strata analysis: settings per split as below, one
# percentile 95% interval of the pooled ratio over the ten repetitions resampled with replacement (4000 draws from a
# fixed generator), and the attained rate of each repetition's cut.
STRATA_SETTINGS = {"test": ("r3e-4_strict_fewest", "r3e-4_liberal_most", "r1e-4_strict_fewest", "r1e-4_liberal_most",
                            "frozen_policy"),
                   "weak_test": ("frozen_policy", "weak_matched_3e-4_strict_fewest", "weak_matched_3e-4_liberal_most",
                                 "weak_matched_1e-4_strict_fewest", "weak_matched_1e-4_liberal_most"),
                   "ood_test": ("frozen_policy",)}
STRATA_VARS = ("family", "layout", "area_bin", "pitch_level", "contrast_tertile", "gradient_tertile")
BOOT_DRAWS, BOOT_GENERATOR = 4000, 20261201
STRATA_KEY = ["detector", "arm", "block", "split", "setting", "variable", "level"]
STRATA_COLS = ("eligible_objects", "reps_with_support", "touches", "hits", "touch_ci95_lo", "touch_ci95_hi",
               "hit_ci95_lo", "hit_ci95_hi", "achieved_rate_mean", "achieved_rate_min", "achieved_rate_max",
               "reps_no_attainable_cut_in_window", "frozen_policy_reps_feasible_heldout")


def cluster_ci(num: np.ndarray, den: np.ndarray, idx: np.ndarray) -> tuple[float, float]:
    """Percentile 95% interval of sum(num)/sum(den) over repetitions resampled with replacement."""
    n, d = num[idx].sum(axis=1), den[idx].sum(axis=1)
    ok = d > 0
    if not ok.any():
        return float("nan"), float("nan")
    r = n[ok] / d[ok]
    return float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))


def recompute_strata(comp: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (strata rows, per-repetition attained rates) recomputed from the per-component rows."""
    held = comp[comp.split.isin(("weak_test", "test", "ood_test"))]
    nv = held.groupby(["split", "layout"]).train_pitch_novel.nunique()
    novelty_layouts = {k for k, v in nv.items() if v == 2}
    keep = comp.apply(lambda r: r.setting in STRATA_SETTINGS.get(r.split, ()), axis=1) & comp.replay_exact.astype(bool)
    c = comp[keep].copy()
    gk0 = ["detector", "arm", "block", "split", "setting"]
    rates = c.groupby(gk0 + ["repetition"]).agg(
        attained_rate=("attained_rate", "first"), n_rate_values=("attained_rate", "nunique"),
        outside_tolerance=("outside_tolerance", "first"),
        feasible=("frozen_policy_feasible_heldout", "first")).reset_index()
    parts = [c.assign(variable="all", level="all")]
    for v in STRATA_VARS:
        parts.append(c.assign(variable=v, level=c[v].astype(str)))
    nov = c[[(s, lay) in novelty_layouts for s, lay in zip(c.split, c.layout)]]
    parts.append(nov.assign(variable="train_pitch_novelty",
                            level=nov.layout + ":" + np.where(nov.train_pitch_novel.astype(bool), "novel",
                                                              "training_pitch")))
    long = pd.concat(parts, ignore_index=True)
    per = long.groupby(STRATA_KEY + ["repetition"]).agg(n=("touch", "size"), t=("touch", "sum"),
                                                        h=("hit", "sum")).reset_index()
    rng = np.random.default_rng(BOOT_GENERATOR)
    idx = rng.integers(0, len(REPS), size=(BOOT_DRAWS, len(REPS)))
    rate_by = {k: g for k, g in rates.groupby(gk0)}
    out = []
    for key, g in per.groupby(STRATA_KEY, sort=False):
        g = g.set_index("repetition")[["n", "t", "h"]].reindex(list(REPS), fill_value=0)
        n, t, h = (g[x].to_numpy(float) for x in ("n", "t", "h"))
        tl, tu = cluster_ci(t, n, idx)
        hl, hu = cluster_ci(h, n, idx)
        rr = rate_by[key[:5]]
        ar = rr.attained_rate.to_numpy(float)
        ot = rr.outside_tolerance.dropna()
        fe = rr.feasible.dropna()
        out.append(dict(zip(STRATA_KEY, key), eligible_objects=int(n.sum()), reps_with_support=int(np.count_nonzero(n)),
                        touches=int(t.sum()), hits=int(h.sum()), touch_ci95_lo=tl, touch_ci95_hi=tu,
                        hit_ci95_lo=hl, hit_ci95_hi=hu, achieved_rate_mean=float(np.mean(ar)),
                        achieved_rate_min=float(np.min(ar)), achieved_rate_max=float(np.max(ar)),
                        reps_no_attainable_cut_in_window=float(ot.astype(bool).sum()) if len(ot) else np.nan,
                        frozen_policy_reps_feasible_heldout=float(fe.astype(bool).sum()) if len(fe) else np.nan))
    return pd.DataFrame(out), rates, per


def d_strata(A):
    global DISPLAY
    st, cr = A / "tables" / "strata", A / "tables" / "common_rate"
    tr = read(st / "strata_traced.csv")
    cn = read(cr / "counts.csv")
    comp = pd.read_csv(st / "components.csv.gz", low_memory=False)
    rec, rates, per = recompute_strata(comp)
    DISPLAY = "tab_failure_strata"
    # every row of the traced strata table, recomputed from the per-component rows
    trk = tr.assign(level=tr.level.astype(str))
    mm = trk.merge(rec, on=STRATA_KEY, how="outer", suffixes=("", "_re"), indicator=True)
    flag("traced strata rows recomputed from the per-component rows (both / traced only / recomputed only)",
         dict(mm._merge.value_counts()), len(tr), int((mm._merge == "both").sum()) == len(tr) == len(rec))
    both = mm[mm._merge == "both"]
    for col in STRATA_COLS:
        a, b = both[col].astype(float).to_numpy(), both[f"{col}_re"].astype(float).to_numpy()
        same_nan = np.isnan(a) & np.isnan(b)
        d = float(np.nanmax(np.where(same_nan, 0.0, np.abs(a - b)))) if len(a) else np.nan
        n_bad = int((~same_nan & ~(np.abs(a - b) <= 1e-12)).sum())
        chk(f"all traced rows: {col} recomputed (max abs diff; {n_bad} of {len(a)} rows differ)", d, 0.0, 1e-12)
    chk("all traced rows: attained rate single-valued within each repetition and cut",
        int((rates.n_rate_values > 1).sum()), 0, 0)
    # derived columns of every traced row, by the rules of the strata export
    gk0 = ["detector", "arm", "block", "split", "setting"]
    rr = rates.copy()
    rr["target"] = np.where(rr.setting.str.contains("3e-4"), 3e-4, np.where(rr.setting.str.contains("1e-4"), 1e-4, np.nan))
    rr["co"] = np.where(rr.target.notna(), (rr.attained_rate < 0.9 * rr.target) | (rr.attained_rate > 1.1 * rr.target),
                        np.nan)
    co = rr.groupby(gk0).co.apply(lambda x: float(x.dropna().astype(bool).sum()) if x.notna().any() else np.nan)
    td = trk.merge(co.rename("co_re").reset_index(), on=gk0, how="left")
    n_ = td.eligible_objects.astype(float)
    t_, h_ = td.touches.astype(float), td.hits.astype(float)
    sup = td.reps_with_support.astype(float)
    a, b = td.reps_reported_cut_outside_window.astype(float).to_numpy(), td.co_re.to_numpy(float)
    bad = int((~((np.isnan(a) & np.isnan(b)) | (a == b))).sum())
    chk(f"all traced rows: repetitions whose reported cut lies outside +-10% of target, recounted ({bad} of {len(td)} "
        "rows differ)", bad, 0, 0)
    for col, want in (("touch_rate", t_ / n_), ("hit_rate", h_ / n_)):
        chk(f"all traced rows: {col} = count / eligible objects (max abs diff)",
            float((td[col].astype(float) - want).abs().max()), 0.0, 1e-15)
    for col, want in (("descriptive_only", (n_ < 10) | (sup < 5)),
                      ("degenerate_touch_interval", (t_ == 0) | (t_ == n_)),
                      ("degenerate_hit_interval", (h_ == 0) | (h_ == n_))):
        bad = int((td[col].astype(str) != want.astype(str)).sum())
        chk(f"all traced rows: {col} by its rule ({bad} rows differ)", bad, 0, 0)
    pop = td.split.map({"test": "nominal held-out fields", "weak_test": "weak held-out fields",
                        "ood_test": "residue held-out fields"})
    chk("all traced rows: rate population from the split (rows differ)", int((pop != td.rate_population).sum()), 0, 0)
    a, b = td.reps_outside_tolerance.astype(float), td.reps_no_attainable_cut_in_window.astype(float)
    chk("all traced rows: source column reps_outside_tolerance = reps_no_attainable_cut_in_window (rows differ)",
        int((~((a.isna() & b.isna()) | (a == b))).sum()), 0, 0)
    second = td[td.addendum.astype(str) == "True"].detector.unique().tolist()
    flag("addendum rows are exactly the second detector's rows", second, ["second_detector_hr_unet"],
         second == ["second_detector_hr_unet"])

    def comparability(r):
        if r.block == "denoising_weak_matched":
            return "weak-matched common rate (denoising ablation block; separate)"
        if r.block == "frozen_policy":
            return "frozen-policy transfer at achieved rate (not a common rate)"
        nf, nc = r.reps_no_attainable_cut_in_window, r.reps_reported_cut_outside_window
        if not pd.isna(nf) and nf > 0:
            return (f"not comparable: no attainable cut within +-10% of target in {int(nf)} of 10 repetitions; "
                    f"this reported cut lies outside the window in {int(nc)} of 10")
        if not pd.isna(nc) and nc > 0:
            return (f"admissible cut in all 10 repetitions, but this reported cut lies outside +-10% of target "
                    f"in {int(nc)} of 10")
        return "common-rate bracket end, attained rate within +-10% of target in all 10 repetitions"

    def report_as(r):
        if str(r.descriptive_only) == "True":
            return "descriptive (sparse cell: <10 truths or <5 repetitions)"
        off = ((0 if pd.isna(r.reps_no_attainable_cut_in_window) else r.reps_no_attainable_cut_in_window) > 0
               or (0 if pd.isna(r.reps_reported_cut_outside_window) else r.reps_reported_cut_outside_window) > 0)
        if str(r.addendum) == "True" and (r.block == "frozen_policy" or off):
            return "descriptive (second-detector addendum; attained rates not comparable)"
        if off:
            return "descriptive (attained rate outside the +-10% window in at least one repetition)"
        if r.block == "frozen_policy":
            return "per-method estimate at its achieved rate; no cross-method comparison"
        return "estimate with repetition-cluster interval"
    for col, fn in (("comparability", comparability), ("report_as", report_as)):
        bad = int((td.apply(fn, axis=1) != td[col]).sum())
        chk(f"all traced rows: {col} label by its rule ({bad} rows differ)", bad, 0, 0)
    # attained rates of the nominal common-rate cuts against the per-repetition common-rate rows
    nom = rates[(rates.split == "test") & rates.setting.str.match(r"r[13]e-4_")]
    cnr = cn[cn.repetition.astype(str).str.fullmatch(r"\d+")].copy()
    cnr["setting"] = np.where(np.isclose(cnr.target.astype(float), 3e-4), "r3e-4_", "r1e-4_") + cnr.cut
    cnr["repetition"] = cnr.repetition.astype(int)
    j = nom.merge(cnr[["detector", "arm", "setting", "repetition", "attained_nominal_rate"]],
                  on=["detector", "arm", "setting", "repetition"], how="left")
    core = j[j.detector.isin(("residual", "deeplabv3_direct", "joint_fused"))]
    flag("nominal cut attained rates found in the common-rate rows", int(core.attained_nominal_rate.notna().sum()),
         len(core), bool(len(core)) and core.attained_nominal_rate.notna().all())
    chk(f"nominal cut attained rates equal the common-rate rows ({len(core)} repetition-cuts; max abs diff)",
        float((core.attained_rate - core.attained_nominal_rate).abs().max()), 0.0, 1e-15)
    # per-repetition eligible truths, touches and hits of the nominal common-rate cuts (stratum "all") against the
    # common-rate rows, which regenerate from the score records for the headline arms
    pa = per[(per.split == "test") & per.setting.str.match(r"r[13]e-4_") & (per.variable == "all")
             & per.detector.isin(("residual", "deeplabv3_direct", "joint_fused"))]
    jc = pa.merge(cnr[["detector", "arm", "setting", "repetition", "eligible_truths", "touches", "hits_min4"]],
                  on=["detector", "arm", "setting", "repetition"], how="left")
    flag("nominal cut per-repetition counts found in the common-rate rows", int(jc.touches.notna().sum()), len(jc),
         bool(len(jc)) and jc.touches.notna().all())
    for a_, b_ in (("n", "eligible_truths"), ("t", "touches"), ("h", "hits_min4")):
        chk(f"nominal cut per-repetition {b_} equal the common-rate rows ({len(jc)} repetition-cuts; max abs diff)",
            float((jc[a_].astype(float) - jc[b_].astype(float)).abs().max()), 0.0, 0)
    ex = read(st / "nominal_strata_extract.csv")
    keys = ["addendum", "detector", "arm", "split_label", "cut", "variable", "level"]
    m = ex.merge(tr, on=keys, how="left", suffixes=("", "_tr"), indicator=True)
    flag("every extract row found in the traced strata table", int((m._merge == "both").sum()), len(ex),
         int((m._merge == "both").sum()) >= len(ex))
    for c in ("eligible_objects", "touches", "hits", "reps_with_support"):
        d = (m[c].astype(float) - m[f"{c}_tr"].astype(float)).abs().max()
        chk(f"extract {c} equals traced value (max abs diff)", d, 0.0, 0)
    a, b = m.reps_reported_cut_outside_window.astype(float), m.reps_reported_cut_outside_window_tr.astype(float)
    chk("extract reps_reported_cut_outside_window equals traced value (rows differ)",
        int((~((a.isna() & b.isna()) | (a == b))).sum()), 0, 0)
    for c in ("comparability", "report_as"):
        chk(f"extract {c} equals traced label (rows differ)", int((m[c] != m[f"{c}_tr"]).sum()), 0, 0)
    # every displayed interval and attained rate, row by row, against the recomputation
    mx = ex.assign(level=ex.level.astype(str)).merge(
        tr.assign(level=tr.level.astype(str))[keys + ["block", "split", "setting"]], on=keys, how="left").merge(
        rec, on=STRATA_KEY, how="left", suffixes=("", "_re"))
    for _, r in mx.iterrows():
        tag = f"{r.detector}|{r.arm}|{r.cut}|{r.variable}={r.level}"
        for col in ("touch_ci95_lo", "touch_ci95_hi", "hit_ci95_lo", "hit_ci95_hi", "achieved_rate_mean",
                    "achieved_rate_min", "achieved_rate_max", "reps_no_attainable_cut_in_window"):
            chk(f"{tag} {col} recomputed", r[f"{col}_re"], r[col], 1e-12)
    for arm in ("bicubic_reference", "sr_lite", "sr_lite_long", "naf_refit", "naf_refit_long"):
        a = ex[(ex.arm == arm) & (ex.detector == "residual") & (ex.cut == "r3e-4_strict_fewest") & (ex.variable == "all")
               & (ex.split_label == "nominal")]
        if len(a) == 0:
            continue
        s = total_row(cn, arm, 3e-4, "strict_fewest")
        chk(f"{arm} strata 'all' touches = common-rate strict total", a.touches.iloc[0], s.touches, 0)
        chk(f"{arm} strata 'all' hits = common-rate strict total", a.hits.iloc[0], s.hits_min4, 0)
    DISPLAY = "tab_weak_residue_frozen"
    fw = read(st / "frozen_weak_residue_extract.csv")
    m = fw.merge(tr[tr.cut == "frozen_policy"], on=["addendum", "detector", "arm", "split_label", "cut"], how="left",
                 suffixes=("", "_tr"))
    m = m[(m.variable == "all") & (m.level == "all")] if "variable" in m else m
    for c in ("eligible_objects", "touches", "hits"):
        d = (m[c].astype(float) - m[f"{c}_tr"].astype(float)).abs().max()
        chk(f"weak/residue {c} equals traced value (max abs diff)", d, 0.0, 0)
    chk("weak/residue comparability equals traced label (rows differ)", int((m.comparability != m.comparability_tr).sum()),
        0, 0)
    fk = ["addendum", "detector", "arm", "split_label", "cut"]
    tf = tr[(tr.cut == "frozen_policy") & (tr.variable == "all")]
    mf = fw.merge(tf[fk + ["block", "split", "setting", "variable", "level"]], on=fk, how="left").assign(
        level="all").merge(rec, on=STRATA_KEY, how="left", suffixes=("", "_re"))
    flag("every weak/residue extract row recomputed from the per-component rows", int(mf.touches_re.notna().sum()),
         len(fw), len(mf) == len(fw) and mf.touches_re.notna().all())
    for _, r in mf.iterrows():
        tag = f"{r.detector}|{r.arm}|{r.split_label}|frozen_policy"
        for col in ("eligible_objects", "touches", "hits", "touch_ci95_lo", "touch_ci95_hi", "achieved_rate_mean",
                    "achieved_rate_min", "achieved_rate_max", "frozen_policy_reps_feasible_heldout"):
            chk(f"{tag} {col} recomputed", r[f"{col}_re"], r[col], 1e-12)
    DISPLAY = "tab_joint_alarms"
    ja = read(st / "joint_alarm_rates.csv")
    for _, r in ja.iterrows():
        chk(f"{r.arm} {r.setting} {r.split} alarms per field = alarms / fields", r.false_alarms_min4 / r.fields,
            r.fa_per_field, 1e-12)
    agg = json.loads((A / "tables" / "frozen_policy" / "frozen_policy_aggregate.json").read_text(encoding="utf-8"))
    for _, r in ja[ja.setting == "frozen_policy"].drop_duplicates("arm").iterrows():
        chk(f"{r.arm} frozen policy nominal FPR mean = frozen-policy aggregate", r.fpr_on_nominal_fields_mean,
            agg[r.arm]["test_fpr"]["mean"], 1e-15)
        chk(f"{r.arm} frozen policy feasible repetitions", r.frozen_policy_reps_feasible_heldout,
            agg[r.arm]["test_feasible"], 0)
    # alarm counts, field counts and attained rates recomputed from the rows beneath them: the per-repetition
    # common-rate rows for nominal and defect-free fields, the per-component rows for weak and residue fields
    for _, r in ja.iterrows():
        tag = f"{r.arm} {r.setting} {r.split}"
        if r.split in ("test", "clean_test"):
            if r.setting == "frozen_policy":
                d = cnr[(cnr.arm == r.arm) & (cnr.detector == r.detector) & (cnr.cut == "frozen_policy")]
            else:
                tgt = 3e-4 if r.setting.startswith("r3e-4") else 1e-4
                d = cnr[(cnr.arm == r.arm) & (cnr.detector == r.detector) & (cnr.cut == "strict_fewest")
                        & np.isclose(cnr.target.astype(float), tgt)]
            fa_c, n_c = ("fa_nominal_min4", "n_nominal_fields") if r.split == "test" else ("fa_clean_min4",
                                                                                          "n_clean_fields")
            fa, nf = d[fa_c].sum(), d[n_c].sum()
            pop_rate = (d.attained_nominal_rate if r.split == "test" else d.clean_field_fpr).to_numpy(float)
            nom = d.attained_nominal_rate.to_numpy(float)
            chk(f"{tag} repetitions found", len(d), 10, 0)
        else:
            d = comp[(comp.arm == r.arm) & (comp.detector == r.detector) & (comp.setting == r.setting)
                     & (comp.split == r.split)]
            fa, nf = d.fa_field.sum(), len(d)
            pop_rate = d.groupby("repetition").attained_rate.first().to_numpy(float)
            chk(f"{tag} repetitions found", len(pop_rate), 10, 0)
            nom = None
        chk(f"{tag} false alarms = sum over repetitions", fa, r.false_alarms_min4, 0)
        chk(f"{tag} fields = sum over repetitions", nf, r.fields, 0)
        for s, f in (("mean", np.mean), ("min", np.min), ("max", np.max)):
            chk(f"{tag} FPR on the alarm population {s}", f(pop_rate), r[f"fpr_on_alarm_population_{s}"], 1e-15)
            if nom is not None and r.setting == "frozen_policy" and r.split == "test":
                chk(f"{tag} FPR on nominal fields {s}", f(nom), r[f"fpr_on_nominal_fields_{s}"], 1e-15)


def d_fit(A):
    global DISPLAY
    ft = A / "tables" / "fit"
    pr = read(ft / "per_repetition.csv")
    res = json.loads((ft / "results.json").read_text(encoding="utf-8"))
    DISPLAY = "tab_fit_validation"
    for col, q, nd in (("srlite_archived_val_l1", 0.03700, 5), ("srlite_long_selected_val_l1", 0.01612, 5),
                       ("naf_refit_20ep_val_l1", 0.03286, 5), ("naf_long_selected_val_l1", 0.02754, 5)):
        chk(f"{col} mean quoted {q}", round(pr[col].mean(), nd), q, 0)
    for col, q in (("P1_delta", (-0.02088, -0.02286, -0.01889)), ("P2_delta", (-0.00532, -0.00623, -0.00441)),
                   ("S4_P1_relative", (-56.2, -58.6, -53.8)), ("S4_P2_relative", (-16.1, -18.4, -13.8))):
        m, lo, hi = t95(pr[col])
        sc, nd = (100.0, 1) if "relative" in col else (1.0, 5)
        for name, v, w in (("mean", m, q[0]), ("lower", lo, q[1]), ("upper", hi, q[2])):
            chk(f"{col} {name} quoted {w}", round(v * sc, nd), w, 0)
        chk(f"{col} lower in 10 of 10", (pr[col] < 0).sum(), 10, 0)
    s2 = res["S2_selected_milestones"]
    for model, col in (("srlite", "srlite_long_selected_milestone"), ("naf", "naf_long_selected_milestone")):
        for ep, n in s2[model]["counts"].items():
            chk(f"{model} repetitions selecting epoch {ep}", int((pr[col] == int(ep)).sum()), n, 0)
    DISPLAY = "tab_training_randomisation"
    s6 = res["S6_training_randomisation"]
    n = 0

    def walk(o, path=""):
        nonlocal n
        if isinstance(o, dict):
            if {"archived_shared_val_l1", "repspecific_val_l1", "env_control_shared_val_l1"} <= set(o):
                a, b, c = o["archived_shared_val_l1"], o["repspecific_val_l1"], o["env_control_shared_val_l1"]
                for k, v in (("repspecific_minus_archived_shared", b - a),
                             ("env_control_minus_archived_shared", c - a),
                             ("repspecific_minus_env_control_shared", b - c)):
                    if k in o:
                        chk(f"{path} {k}", v, o[k], 1e-15)
                        n += 1
            for k, v in o.items():
                walk(v, f"{path}/{k}")
    walk(s6)
    flag("training-randomisation differences checked (count)", n, "18", n == 18)
    for model, q in (("srlite", (0.00965, 0.00699, 0.00052)), ("joint", (0.01517, 0.01306, 0.00727))):
        for rep, w in zip(("11", "13", "17"), q):
            chk(f"{model} r{rep} repetition-specific - archived shared quoted {w}",
                round(s6[rep][model]["repspecific_minus_archived_shared"], 5), w, 0)


def d_quoted(A):
    """Values quoted in data_display_manifest.csv (expected_output) that the sections above do not check verbatim."""
    global DISPLAY
    T = A / "tables"
    DISPLAY = "tab_external"
    e = read(T / "external" / "external_primary_rows.csv").set_index("arm")
    for arm, fpr, feas in (("bicubic_reference", 93.47, 0), ("naf_refit", 76.62, 1), ("sr_lite", 2.87, 8),
                           ("deeplabv3", 2.21, 7)):
        chk(f"{arm} quoted clean-region FPR {fpr}e-4", round(float(e.loc[arm, "clean_region_fpr_mean"]) * 1e4, 2), fpr, 0)
        chk(f"{arm} quoted feasible {feas} of 10", e.loc[arm, "feasible_at_4.5e-4"], feas, 0)
    DISPLAY = "tab_external_score_paths"
    c = read(T / "external" / "deeplabv3_path_contrasts.csv")
    bc = c[c.contrast.str.startswith("DeepLabV3 B - C")].set_index("metric")
    chk("B-C recall quoted -0.00593", round(float(bc.loc["image_macro_recall", "mean"]), 5), -0.00593, 0)
    chk("B-C recall lower in 10 of 10", bc.loc["image_macro_recall", "n_negative"], 10, 0)
    chk("B-C FPR quoted -1.74e-5", round(float(bc.loc["clean_region_fpr", "mean"]) * 1e5, 2), -1.74, 0)
    chk("B-C FPR lower in 10 of 10", bc.loc["clean_region_fpr", "n_negative"], 10, 0)
    DISPLAY = "tab_external_legacy"
    lg = read(T / "external" / "per_rep_legacy_membership.csv")
    for col, n in (("n_fpr_fields", 4591), ("n_recall_fields", 4365), ("n_class6_fields", 227)):
        flag(f"legacy {col} = {n} in every row", sorted(lg[col].unique()), [n], set(lg[col].unique()) == {n})
    DISPLAY = "tab_track_b_archived"
    t8 = read(T / "track_b" / "t8_track_b_common_rate.csv")
    u = t8[(t8.arm == "unet_lr") & np.isclose(t8.target_rate.astype(float), 3e-4)].iloc[0]
    chk("U-Net quoted 62 hits at 3e-4", u.individual_defect_hits_one_to_one_min4, 62, 0)
    chk("U-Net quoted admissible minimum 60", u.admissible_hits_min4_min, 60, 0)
    chk("U-Net quoted admissible maximum 63", u.admissible_hits_min4_max, 63, 0)
    DISPLAY = "tab_track_b_contrasts"
    c8 = read(T / "track_b" / "t8_track_b_contrasts.csv")
    r = c8[(c8.arm == "unet_lr") & (c8.reference_arm == "bicubic_reference") & np.isclose(c8.target_rate.astype(float), 3e-4)
           & (c8.endpoint == "hit_admissible_set_min4")].iloc[0]
    chk("U-Net minus bicubic quoted lower limit +2.67", round(float(r.lower95_L), 2), 2.67, 0)
    flag("U-Net minus bicubic label more", r.label, "more", r.label == "more")
    DISPLAY = "tab_track_b_frozen_policy"
    f8 = read(T / "track_b" / "t8_track_b_frozen_policy.csv").set_index("arm")
    for arm, n in (("deeplabv3", 10), ("unet_lr", 1), ("aspp_lr", 0)):
        chk(f"{arm} quoted held-out feasible {n}", f8.loc[arm, "heldout_feasible_reps_nominal_fpr_le_4.5e-4"], n, 0)
    DISPLAY = "tab_padim_one_repetition"
    p8 = read(T / "track_b" / "t8_padim_one_repetition.csv")
    r = p8[(p8.rule == "common_rate_strict_fewest") & np.isclose(p8.target_rate.astype(float), 3e-4)].iloc[0]
    chk("PaDiM quoted 5 hits", r.individual_defect_hits_one_to_one_min4, 5, 0)
    chk("PaDiM quoted 20 touches", r.mask_touches, 20, 0)
    chk("PaDiM eligible truths 48", r.eligible_truths, 48, 0)
    DISPLAY = "tab_pitch_control"
    pc = read(T / "pitch" / "contrasts_T5.csv")
    j = pc[(pc.method == "joint") & (pc.set == "P") & (pc.endpoint == "fpr") & (pc.effect == "main_pitch")].iloc[0]
    chk("joint P FPR main pitch positive in 10 of 10", j.n_positive, 10, 0)
    DISPLAY = "tab_denoising"
    d = read(T / "common_rate" / "denoising.csv")
    s = d[(d.rule == "shared_frozen_lanczos_rule") & (d.split == "nominal") & (d.quantity == "clean_fpr")
          & (d.repetition.astype(str) == "summary")].iloc[0]
    for c, q in (("mean", 3.21), ("lower95", 2.71), ("upper95", 3.71)):
        chk(f"shared rule nominal FPR {c} quoted {q}e-4", round(float(s[c]) * 1e4, 2), q, 0)
    s = d[(d.rule == "matched_1e-04") & (d.split == "nominal") & (d.quantity == "touch_plateau_ends_bounds")
          & (d.repetition.astype(str) == "summary")].iloc[0]
    chk("1e-4 upper limit of U_touch quoted -2.82", round(float(s.upper95_U), 2), -2.82, 0)


SECTIONS = {"common_rate": d_common_rate, "track_a_baselines": d_track_a_baselines,
            "denoising_fidelity": d_denoising_fidelity, "denoising_labels": d_denoising_labels, "external": d_external,
            "track_b": d_track_b, "second_detector": d_second_detector, "pitch": d_pitch, "strata": d_strata,
            "fit": d_fit, "quoted": d_quoted}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--artifacts", type=Path, default=Path(__file__).resolve().parents[1] / "artifacts")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--display", default=None, help="only the checks of this display id")
    ap.add_argument("--label-coverage", type=Path, default=None,
                    help="also write one row per re-derived denoising label (rule applied, staged and recomputed label)")
    a = ap.parse_args()
    for fn in SECTIONS.values():
        fn(a.artifacts)
    if a.label_coverage is not None:
        a.label_coverage.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(DEN_LABELS).to_csv(a.label_coverage, index=False, lineterminator="\n")
    checks = [c for c in CHECKS if a.display in (None, c["display"])]
    if not checks:
        raise SystemExit(f"no checks for display {a.display!r}")
    by = {}
    for c in checks:
        d = by.setdefault(c["display"], {"checks": 0, "failed": 0})
        d["checks"] += 1
        d["failed"] += int(not c["ok"])
    bad = [c for c in checks if not c["ok"]]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"n_checks": len(checks), "n_failed": len(bad), "by_display": by, "failed": bad,
                                 "checks": checks}, indent=1, default=float), encoding="utf-8")
    for d, v in by.items():
        print(f"{d:32s} {v['checks']:5d} checks, {v['failed']} failed")
    print(f"tables: {len(checks)} checks, {len(bad)} failed")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
