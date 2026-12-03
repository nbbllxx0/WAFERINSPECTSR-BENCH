"""Check the second detector's pre-sigmoid rescoring (post hoc) from its derived per-repetition records.

What this check does: it reads the ten derived records in
artifacts/tables/second_detector_presigmoid/records_r<rep>.json, recomputes from them every row of the three
staged tables in the same folder (paired bounds and two-schedule decisions for both score domains, strict-cut
sums, tie and saturation summary), and compares each cell with the staged table. It also re-derives the
sigmoid-score rows against the prespecified second-detector table
artifacts/tables/second_detector/det2_paired_bounds.csv (per-repetition bounds, summaries and decision labels).

What it does not do: it does not regenerate the logits. Regenerating them needs the trained second-detector
weights, the reconstructed images and the benchmark images of each repetition, which this repository does not
distribute. The records state, for each arm and repetition, whether the original run passed its parity checks
(model output equal to the stored sigmoid map; sigmoid of the logit equal to the output; finite logits) and
whether the sigmoid score reproduced the prespecified result; this check requires those flags to be true but
cannot re-establish them.

Rules (unchanged from the prespecified second-detector analysis; only the score differs):
  per repetition, L and U are conservative bounds of (learned - bicubic) one-to-one hits over the admissible cuts
  (minimum component area 4, and 1 as a sensitivity), or of touches at the plateau ends; an input pair is
  comparable when neither input lies outside the +/-10% rate window. Two-schedule decision for hits:
  'unresolved_rate_not_comparable' if any repetition of either schedule is not comparable, else 'fewer' if the
  upper two-sided 95% t-limit of mean U is below zero under both schedules, 'more' if the lower limit of mean L is
  above zero under both, else 'unresolved'. Touches use the same interval rule without the comparability gate.

Usage:
    python companion/verify_presigmoid_rescore.py --artifacts artifacts --out outputs/presigmoid_check.json
Exit status 0 only if every check passes.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.stats import t as t_dist

REPS = (7, 11, 13, 17, 19, 23, 29, 31, 37, 41)
REF = "bicubic_reference"
ARMS = (REF, "sr_lite", "sr_lite_long", "naf_refit", "naf_refit_long", "true_hr")
LEARNED = ("sr_lite", "sr_lite_long", "naf_refit", "naf_refit_long", "true_hr")
PAIRS = {"sr_lite": ("sr_lite", "sr_lite_long"), "naf_refit": ("naf_refit", "naf_refit_long")}
SCHED = {"sr_lite": "submitted", "naf_refit": "submitted", "sr_lite_long": "longer", "naf_refit_long": "longer",
         "true_hr": "reference"}
DOMAINS = ("sigmoid_native", "logit_rank")
TARGETS = ("3e-04", "1e-04")
EPS = ("hit_admissible_set_min4", "touch_plateau_ends", "hit_admissible_set_min1_sensitivity")
TABLES = ("paired_bounds_logit_vs_sigmoid.csv", "strict_cut_sums.csv", "tie_and_saturation.csv")
CHECKS: list[dict] = []


def record(name: str, ok: bool, detail=None) -> None:
    CHECKS.append({"check": name, "pass": bool(ok), **({"detail": detail} if detail is not None else {})})


def tlim(x) -> tuple[float, float, float]:
    x = np.asarray(x, dtype=float)
    m = float(x.mean())
    half = float(t_dist.ppf(0.975, x.size - 1) * x.std(ddof=1) / math.sqrt(x.size))
    return m, m - half, m + half


def bounds(R, dom, learned, tk, ep):
    Lb, Ub, comp, floor = [], [], [], 0
    for r in REPS:
        lt = R[r]["arms"][learned][dom]["targets"][tk]
        rt = R[r]["arms"][REF][dom]["targets"][tk]
        if ep == "touch_plateau_ends":
            Lb.append(lt["cuts"]["strict_fewest"]["touches"] - rt["cuts"]["liberal_most"]["touches"])
            Ub.append(lt["cuts"]["liberal_most"]["touches"] - rt["cuts"]["strict_fewest"]["touches"])
        else:
            k = "sweep_min4" if ep == "hit_admissible_set_min4" else "sweep_min1"
            Lb.append(lt[k]["hits_min"] - rt[k]["hits_max"])
            Ub.append(lt[k]["hits_max"] - rt[k]["hits_min"])
        comp.append(not (lt["bracket"]["outside_tolerance"] or rt["bracket"]["outside_tolerance"]))
        floor += int(rt["sweep_min4"]["hits_min"] == 0)
    return Lb, Ub, comp, floor


def label(Lb, Ub, comparable_all) -> str:
    if comparable_all is False:
        return "unresolved_rate_not_comparable"
    if tlim(Ub)[2] < 0:
        return "fewer"
    return "more" if tlim(Lb)[1] > 0 else "unresolved"


def two_schedule(per: dict, gate: bool) -> str:
    if gate and not all(all(c) for (_, _, c) in per.values()):
        return "unresolved_rate_not_comparable"
    if all(tlim(U)[2] < 0 for (_, U, _) in per.values()):
        return "fewer"
    if all(tlim(L)[1] > 0 for (L, _, _) in per.values()):
        return "more"
    return "unresolved"


def recompute(R) -> dict[str, list[dict]]:
    rows, store = [], {}
    for dom in DOMAINS:
        for a in LEARNED:
            for tk in TARGETS:
                for ep in EPS:
                    Lb, Ub, comp, floor = bounds(R, dom, a, tk, ep)
                    mL, lL, _ = tlim(Lb)
                    mU, _, uU = tlim(Ub)
                    rows.append({"score_domain": dom, "contrast": f"{a} - {REF}", "learned_arm": a,
                                 "schedule": SCHED[a], "target": tk, "endpoint": ep,
                                 **{f"L_r{r:02d}": Lb[i] for i, r in enumerate(REPS)},
                                 **{f"U_r{r:02d}": Ub[i] for i, r in enumerate(REPS)},
                                 "mean_L": mL, "lower95_L": lL, "mean_U": mU, "upper95_U": uU,
                                 "reps_U_lt_0": sum(u < 0 for u in Ub), "reps_L_gt_0": sum(v > 0 for v in Lb),
                                 "reps_outside_tolerance": sum(not c for c in comp),
                                 "reference_floor_reps": floor if ep.startswith("hit") else None,
                                 "single_schedule_interval_label": label(
                                     Lb, Ub, None if ep == "touch_plateau_ends" else all(comp))})
                    store[(dom, a, tk, ep)] = (Lb, Ub, comp)
        for m, (sub, lon) in PAIRS.items():
            for tk in TARGETS:
                for ep in EPS:
                    per = {"submitted": store[(dom, sub, tk, ep)], "longer": store[(dom, lon, tk, ep)]}
                    rows.append({"score_domain": dom, "contrast": f"{m} (submitted and longer fit) - {REF}",
                                 "learned_arm": f"{sub} + {lon}", "schedule": "submitted and longer", "target": tk,
                                 "endpoint": ep, "status": "two_schedule_decision",
                                 "outcome": two_schedule(per, gate=ep.startswith("hit"))})
    sums = []
    for dom in DOMAINS:
        for a in ARMS:
            for tk in TARGETS:
                c = [R[r]["arms"][a][dom]["targets"][tk]["cuts"]["strict_fewest"] for r in REPS]
                b = [R[r]["arms"][a][dom]["targets"][tk]["bracket"] for r in REPS]
                sw = [R[r]["arms"][a][dom]["targets"][tk]["sweep_min4"] for r in REPS]
                sums.append({"score_domain": dom, "arm": a, "target": tk,
                             "strict_hits_min4_sum": sum(x["hits_min4"] for x in c),
                             "strict_touches_sum": sum(x["touches"] for x in c),
                             "eligible_truths_sum": sum(x["eligible_truths"] for x in c),
                             "admissible_hits_min_sum": sum(x["hits_min"] for x in sw),
                             "admissible_hits_max_sum": sum(x["hits_max"] for x in sw),
                             "strict_attained_rate_mean": float(np.mean([x["attained_rate"] for x in c])),
                             "strict_attained_rate_min": min(x["attained_rate"] for x in c),
                             "strict_attained_rate_max": max(x["attained_rate"] for x in c),
                             "admissible_rate_min": min(x["rate_min"] for x in b),
                             "admissible_rate_max": max(x["rate_max"] for x in b),
                             "reps_outside_tolerance": sum(bool(x["outside_tolerance"]) for x in b),
                             "reps_wide_bracket": sum(bool(x["wide"]) for x in b),
                             "fa_composite_per_field_strict_mean": float(np.mean(
                                 [x["fa_per_field_composite_min4"] for x in c]))})
    ties = []
    for a in ARMS:
        for r in REPS:
            x = R[r]["arms"][a]
            s, g, sat = x["sigmoid_native"], x["logit_rank"], x["saturation_nominal_clean"]
            ties.append({"arm": a, "repetition": r,
                         "sigmoid_top_tie_rate": s["tie"]["rate_carried_by_top_tie_group"],
                         "sigmoid_top_tie_clean_pixels": s["tie"]["clean_pixels_tied_at_max"],
                         "sigmoid_n_levels": s["tie"]["n_levels"],
                         "logit_top_tie_rate": g["tie"]["rate_carried_by_top_tie_group"],
                         "logit_top_tie_clean_pixels": g["tie"]["clean_pixels_tied_at_max"],
                         "logit_n_levels": g["tie"]["n_levels"],
                         "nominal_clean_pixels_sigmoid_eq_1": sat["clean_pixels_sigmoid_eq_1"],
                         "distinct_logits_among_saturated": sat["distinct_logits_among_them"],
                         "logit_min_among_saturated": sat["logit_min_among_them"],
                         "logit_max_among_saturated": sat["logit_max_among_them"],
                         **{f"{d}_outside_tolerance_{t}": x[dom]["targets"][tk]["bracket"]["outside_tolerance"]
                            for t, tk in (("3e-4", "3e-04"), ("1e-4", "1e-04"))
                            for d, dom in (("sigmoid", "sigmoid_native"), ("logit", "logit_rank"))}})
    order = ["arm", "repetition", "sigmoid_top_tie_rate", "sigmoid_top_tie_clean_pixels", "sigmoid_n_levels",
             "logit_top_tie_rate", "logit_top_tie_clean_pixels", "logit_n_levels", "nominal_clean_pixels_sigmoid_eq_1",
             "distinct_logits_among_saturated", "logit_min_among_saturated", "logit_max_among_saturated",
             "sigmoid_outside_tolerance_3e-4", "logit_outside_tolerance_3e-4", "sigmoid_outside_tolerance_1e-4",
             "logit_outside_tolerance_1e-4"]
    ties = [{k: t[k] for k in order} for t in ties]
    return {TABLES[0]: rows, TABLES[1]: sums, TABLES[2]: ties}


def same(got, want: str, tol: float = 1e-9) -> bool:
    """Compare a recomputed value with a staged CSV cell (blank = None; booleans as True/False)."""
    if got is None:
        return want == ""
    if isinstance(got, (bool, np.bool_)):
        return want == str(bool(got))
    if isinstance(got, str):
        return want == got
    try:
        w = float(want)
    except ValueError:
        return False
    g = float(got)
    if isinstance(got, (int, np.integer)):
        return w == g
    return (math.isnan(g) and math.isnan(w)) or abs(g - w) <= tol * max(1.0, abs(w))


def compare_table(name: str, mine: list[dict], path: Path) -> None:
    with path.open(encoding="utf-8", newline="") as fh:
        rd = csv.DictReader(fh)
        staged = list(rd)
        cols = rd.fieldnames or []
    record(f"{name}: row count", len(staged) == len(mine), {"staged": len(staged), "recomputed": len(mine)})
    bad = []
    for i, (m, s) in enumerate(zip(mine, staged)):
        for k in cols:
            if not same(m.get(k), s[k]):
                bad.append([i + 2, k, s[k], None if m.get(k) is None else str(m.get(k))])
        extra = [k for k in m if k not in cols]
        if extra:
            bad.append([i + 2, "columns missing from staged table", extra])
    record(f"{name}: every cell recomputed from the records", not bad, bad[:20] or None)


def compare_prespecified(mine: list[dict], path: Path) -> None:
    """Sigmoid-score rows must equal the prespecified second-detector table (bounds, summaries, labels)."""
    with path.open(encoding="utf-8", newline="") as fh:
        ref = list(csv.DictReader(fh))
    bad, n = [], 0
    for row in mine:
        if row["score_domain"] != "sigmoid_native":
            continue
        n += 1
        tgt = float(row["target"])
        if row.get("status") == "two_schedule_decision":
            sub = row["learned_arm"].split(" + ")[0]
            cand = [x for x in ref if x["status"] == "confirmatory_two_schedule_decision" and x["method"] == sub
                    and abs(float(x["target"]) - tgt) < 1e-12 and x["endpoint"] == row["endpoint"]]
            if len(cand) != 1 or cand[0]["outcome"] != row["outcome"]:
                bad.append([row["contrast"], row["target"], row["endpoint"], row["outcome"],
                            [c["outcome"] for c in cand]])
            continue
        cand = [x for x in ref if x["learned_arm"] == row["learned_arm"] and x["reference_arm"] == REF
                and abs(float(x["target"]) - tgt) < 1e-12 and x["endpoint"] == row["endpoint"]
                and x["status"] in ("confirmatory", "reference")]
        if len(cand) != 1:
            bad.append([row["contrast"], row["target"], row["endpoint"], "row_not_found", len(cand)])
            continue
        c = cand[0]
        keys = [k for k in row if k.startswith(("L_r", "U_r"))] + ["mean_L", "lower95_L", "mean_U", "upper95_U",
                                                                   "reps_U_lt_0", "reps_L_gt_0",
                                                                   "reps_outside_tolerance"]
        diff = [k for k in keys if not same(row[k], c[k])]
        if diff:
            bad.append([row["contrast"], row["target"], row["endpoint"], diff])
    record("sigmoid-score rows equal the prespecified second-detector table", not bad and n == 42,
           {"rows_compared": n, "mismatches": bad[:20]})


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--artifacts", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    folder = a.artifacts / "tables" / "second_detector_presigmoid"
    R = {r: json.loads((folder / f"records_r{r}.json").read_text(encoding="utf-8")) for r in REPS}
    record("ten repetitions with all six arms", all(R[r]["repetition"] == r and set(R[r]["arms"]) == set(ARMS)
                                                    for r in REPS))
    flags = {f"r{r}:{arm}": [x["status"] == "scored", *x["parity"].values(),
                             x["sigmoid_native_reproduces_prespecified_result"],
                             x["rank_transform_distinct_and_ordered"]]
             for r in REPS for arm, x in R[r]["arms"].items()}
    failed = sorted(k for k, v in flags.items() if not all(v))
    record("recorded parity and reproduction flags are true for every arm and repetition", not failed,
           failed or None)
    mine = recompute(R)
    for name in TABLES:
        compare_table(name, mine[name], folder / name)
    pre = a.artifacts / "tables" / "second_detector" / "det2_paired_bounds.csv"
    if pre.exists():
        compare_prespecified(mine[TABLES[0]], pre)
    else:
        record("sigmoid-score rows equal the prespecified second-detector table", False, f"{pre} not found")
    q1 = {r["learned_arm"]: r["outcome"] for r in mine[TABLES[0]] if r.get("status") == "two_schedule_decision"
          and r["target"] == "3e-04" and r["endpoint"] == "hit_admissible_set_min4" and r["score_domain"] == "logit_rank"}
    ok = all(c["pass"] for c in CHECKS)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"pass": ok, "pre_sigmoid_primary_decisions": q1, "checks": CHECKS}, indent=1) + "\n",
                     encoding="utf-8")
    for c in CHECKS:
        print(("PASS " if c["pass"] else "FAIL ") + c["check"])
    print("ALL PASS" if ok else "CHECK FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
