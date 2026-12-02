"""Regenerate the headline localisation counts and the all-cut paired hit bounds from the sparse score records.

Reads only artifacts/score_records (written by export_score_records.py) and, for the comparison, the staged
result tables in artifacts/tables/common_rate. No score map, image or checkpoint is needed.

Each field's score map is rebuilt as follows: recorded pixels keep their exact native score; every other pixel
gets the value 0.0. The rebuild is exact for every cut above the record floor, which is checked here:
  - the floor is a positive score, and every recorded score is at or above it;
  - at both targets, the admissible range of the frozen rule lies strictly above the floor, and so do the strict
    and liberal levels and their exact-level ranges;
  - the floor is itself an attainable rate level computed from complete tie groups.
The frozen scorer (scoring.py) then computes, per arm, repetition and target (3e-4 and 1e-4, predicted
components of at least 4 pixels):
  - the bracket and the counts at the strict cut (fewest-pixel end of the strict level);
  - the exact minimum and maximum of localised hits, touches and false alarms over every admissible cut;
  - the exact hit ranges over the strict and the liberal level;
and, per learned method and schedule, the paired bounds L = learned min - bicubic max and U = learned max -
bicubic min, their 95% t-limits over the ten repetitions and the frozen decision rule.

Usage:
    python companion/regenerate_bounds.py --records artifacts/score_records \
        --tables artifacts/tables/common_rate --out outputs/regenerated
Exit status 0 only if every regenerated value equals its staged source value.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scoring as S  # noqa: E402

ARMS = ("bicubic_reference", "sr_lite", "sr_lite_long", "naf_refit", "naf_refit_long", "true_hr")
TARGETS = (S.PRIMARY_TARGET, S.SENSITIVITY_TARGET)
METHODS = {"sr_lite": {"submitted": "sr_lite", "longer": "sr_lite_long"},
           "naf_refit": {"submitted": "naf_refit", "longer": "naf_refit_long"}}
RATE_TOL = 1e-12          # absolute tolerance for rates printed in the CSV (17 significant digits)


def tstr(t: float) -> str:
    return "0.0003" if t == S.PRIMARY_TARGET else "0.0001"


def load_masks(path: Path) -> dict:
    with np.load(path) as z:
        d = {k: z[k] for k in z.files}
    h, w = (int(v) for v in d["shape"])
    d["defect"] = np.unpackbits(d["defect_mask_packed"], axis=-1, count=w).astype(bool)
    d["clean"] = np.unpackbits(d["clean_mask_packed"], axis=-1, count=w).astype(bool)
    return d


def rebuild(m: dict, rec: dict) -> tuple[list[S.Field], list[S.Field], list[str]]:
    """Fields rebuilt from the records alone; returns (nominal, clean, problems)."""
    problems = []
    nf = m["archive_index"].size
    h, w = (int(v) for v in m["shape"])
    maps = np.zeros((nf, h, w), np.float32)
    maps[rec["field"].astype(int), rec["y"].astype(int), rec["x"].astype(int)] = rec["score"]
    floor = np.float32(rec["floor"])
    if not floor > 0:
        problems.append(f"floor {floor} is not positive")
    if rec["score"].size and float(rec["score"].min()) < float(floor):
        problems.append("a recorded score lies below the floor")
    fields = [S.make_field(maps[i], m["defect"][i], m["clean"][i]) for i in range(nf)]
    for i, f in enumerate(fields):
        if f.n_clean != int(m["n_clean"][i]):
            problems.append(f"field {i}: clean-pixel denominator differs from the clean mask")
        if f.n_truth != int(m["n_truth"][i]):
            problems.append(f"field {i}: eligible-truth count differs")
    tl = np.zeros((nf, h, w), np.int64)
    tl[m["truth_field"].astype(int), m["truth_y"].astype(int), m["truth_x"].astype(int)] = m["truth_label"]
    if not all(np.array_equal(tl[i], fields[i].tlab) for i in range(nf)):
        problems.append("stored truth components differ from the labelled defect mask")
    nom = [fields[i] for i in range(nf) if m["is_nominal"][i]]
    cln = [fields[i] for i in range(nf) if not m["is_nominal"][i]]
    return nom, cln, problems


def level_index(lv: S.RateLevels, tau: float) -> int | None:
    k = np.nonzero(lv.values == np.float32(tau))[0]
    return int(k[0]) if k.size else None


def level_bracket(lv: S.RateLevels, k: int, target: float) -> S.Bracket:
    """Admissible range = exactly the plateau of rate level k (k = -1: the zero-rate plateau)."""
    v, r = lv.values, lv.rates
    if k < 0:
        return S.Bracket(target, 0.0, float(np.nextafter(np.float32(v[0]), np.float32(np.inf))), 0.0, None,
                         (0.0, 0.0), 0, False, float("inf"), float(v[0]), 0.0, 0.0, True)
    rk = float(r[k])
    lo = float(v[k + 1]) if k + 1 < v.size else -np.inf
    return S.Bracket(target, rk, float(v[k]), rk, float(v[k]), (rk, rk), 1, False, float(v[k]), lo, rk, rk, False)


def analyze(nom, cln, floor: float, target: float) -> tuple[dict, list[str]]:
    problems = []
    lv = S.rate_levels(nom)
    fl = np.float32(floor)
    kf = level_index(lv, float(fl))
    if kf is None:
        problems.append("the floor is not an attainable rate level of the rebuilt maps")
    br = S.bracket(lv, target)
    if not (np.float32(br.tau_lo_exclusive) >= fl):
        problems.append(f"admissible range reaches below the floor at {target:g}")
    zero = br.strict_rate == 0.0 and level_index(lv, br.strict_tau) is None
    ks = -1 if zero else level_index(lv, br.strict_tau)
    kl = None if br.liberal_tau is None else level_index(lv, br.liberal_tau)
    for name, k in (("strict", ks), ("liberal", kl)):
        if k is not None and k >= 0 and (k + 1 >= lv.values.size or lv.values[k + 1] < fl):
            problems.append(f"{name} level plateau reaches below the floor at {target:g}")
    sw = S.sweep(nom, cln, br, 4)
    strict_tau = float("inf") if zero else float(lv.values[ks])
    mask = (lambda f: np.zeros(f.score.shape, bool)) if zero else (lambda f: f.score >= np.float32(strict_tau))
    ev = [S.evaluate_mask(f, mask(f), 4) for f in nom]
    out = {"outside_tolerance": br.outside_tolerance, "strict_tau_native": br.strict_tau,
           "liberal_tau_native": br.liberal_tau, "hits_min": sw.hits_min, "hits_max": sw.hits_max,
           "touches_min": sw.touches_min, "touches_max": sw.touches_max, "fa_composite_min": sw.fa_min,
           "fa_composite_max": sw.fa_max, "rate_min": sw.rate_min, "rate_max": sw.rate_max,
           "masks_evaluated": sw.n_masks, "hits_at_strict_fewest": int(sum(e.hits for e in ev)),
           "touches_at_strict_fewest": int(sum(e.touches for e in ev)),
           "rate_at_strict_fewest": float(np.mean([e.fp_clean / max(f.n_clean, 1) for e, f in zip(ev, nom)]))}
    sp = S.sweep(nom, cln, level_bracket(lv, ks, target), 4)
    out["strict_level_hits_min4_lo"], out["strict_level_hits_min4_hi"] = sp.hits_min, sp.hits_max
    if kl is not None:
        lp = sp if kl == ks else S.sweep(nom, cln, level_bracket(lv, kl, target), 4)
        out["liberal_level_hits_min4_lo"], out["liberal_level_hits_min4_hi"] = lp.hits_min, lp.hits_max
    return out, problems


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def same(a, b) -> bool:
    """Compare a regenerated value with a CSV cell (integers and booleans exactly, rates within RATE_TOL)."""
    if isinstance(a, bool):
        return str(a) == b
    if isinstance(a, (int, np.integer)):
        return b != "" and float(b) == float(a) and float(b).is_integer()
    if a is None:
        return b in ("", "None", "nan")
    return b != "" and abs(float(b) - float(a)) <= RATE_TOL


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--records", type=Path, required=True)
    ap.add_argument("--tables", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    problems: list[str] = []
    res: dict = {}
    for rep in S.REPETITIONS:
        m = load_masks(a.records / f"masks_r{rep}.npz")
        for arm in ARMS:
            with np.load(a.records / f"scores_{arm}_r{rep}.npz") as z:
                rec = {k: z[k] for k in ("floor", "field", "y", "x", "score")}
            nom, cln, pr = rebuild(m, rec)
            problems += [f"{arm} r{rep}: {p}" for p in pr]
            for t in TARGETS:
                out, pr = analyze(nom, cln, float(rec["floor"]), t)
                problems += [f"{arm} r{rep} {t:g}: {p}" for p in pr]
                res[(arm, rep, t)] = out
        print(f"r{rep} done ({time.perf_counter() - t0:.0f} s)", flush=True)

    # ---- per-repetition values against the staged localisation table
    loc = {(r["arm"], r["repetition"], r["target"]): r for r in read_csv(a.tables / "localization.csv")
           if r["min_area"] == "4"}
    rows, n_cells, mism = [], 0, []
    for (arm, rep, t), out in res.items():
        src = loc.get((arm, str(rep), tstr(t)))
        row = {"arm": arm, "repetition": rep, "target": tstr(t), **out}
        rows.append(row)
        if src is None:
            mism.append([arm, rep, tstr(t), "row missing in localization.csv"])
            continue
        for k, v in out.items():
            if k == "masks_evaluated":
                continue                      # sweep bookkeeping; the source counts every field
            n_cells += 1
            if not same(v, src[k]):
                mism.append([arm, rep, tstr(t), k, v, src[k]])
    with (a.out / "regenerated_localization.csv").open("w", encoding="utf-8", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

    # ---- strict-cut ten-repetition totals against the staged counts table
    cnt = {(r["arm"], r["target"]): r for r in read_csv(a.tables / "counts.csv")
           if r["repetition"] == "all_10_sum_counts_mean_rates" and r["cut"] == "strict_fewest"}
    totals = []
    for arm in ARMS:
        for t in TARGETS:
            h = sum(res[(arm, r, t)]["hits_at_strict_fewest"] for r in S.REPETITIONS)
            tc = sum(res[(arm, r, t)]["touches_at_strict_fewest"] for r in S.REPETITIONS)
            src = cnt[(arm, tstr(t))]
            ok = int(src["hits_min4"]) == h and int(src["touches"]) == tc
            n_cells += 2
            if not ok:
                mism.append([arm, "all_10", tstr(t), "strict totals", [h, tc], [src["hits_min4"], src["touches"]]])
            totals.append({"arm": arm, "target": tstr(t), "hits_strict_cut": h, "touches_strict_cut": tc,
                           "eligible_truths": int(src["eligible_truths"]), "source_hits": int(src["hits_min4"]),
                           "source_touches": int(src["touches"]), "match": ok})

    # ---- paired all-cut bounds and the frozen decision rule against the staged paired-bounds table
    pb = read_csv(a.tables / "paired_bounds.csv")
    heads = []
    for meth, sched in METHODS.items():
        for t in TARGETS:
            bounds, comp = {}, {}
            for s, arm in sched.items():
                bounds[s], comp[s] = {}, {}
                for r in S.REPETITIONS:
                    lr, br_ = res[(arm, r, t)], res[("bicubic_reference", r, t)]
                    bounds[s][r] = (int(lr["hits_min"] - br_["hits_max"]), int(lr["hits_max"] - br_["hits_min"]))
                    comp[s][r] = not (lr["outside_tolerance"] or br_["outside_tolerance"])
            dec = S.headline_decision(bounds, comp)
            for s, arm in sched.items():
                src = [x for x in pb if x["contrast"] == f"{arm} - bicubic_reference" and x["schedule"] == s
                       and x["status"] == "confirmatory" and x["target"] == tstr(t) and x["population"] == "nominal"
                       and x["endpoint"] == "hit_admissible_set_min4"]
                ps = dec["per_schedule"][s]
                row = {"method": meth, "schedule": s, "arm": arm, "target": tstr(t),
                       "per_repetition_L": [bounds[s][r][0] for r in S.REPETITIONS],
                       "per_repetition_U": [bounds[s][r][1] for r in S.REPETITIONS],
                       "mean_U": ps["mean_U"], "upper95_U": ps["upper95_U"], "lower95_L": ps["lower95_L"],
                       "reps_U_lt_0": ps["reps_U_lt_0"], "decision_both_schedules": dec["outcome"]}
                if len(src) != 1:
                    mism.append([arm, tstr(t), "paired-bounds row not unique", len(src)])
                else:
                    x = src[0]
                    chk = {"upper95_U": same(ps["upper95_U"], x["upper95_U"]),
                           "lower95_L": same(ps["lower95_L"], x["lower95_L"]),
                           "mean_U": same(ps["mean_U"], x["mean_U"]),
                           "per_repetition": all(int(x[f"L_r{r:02d}"]) == bounds[s][r][0]
                                                 and int(x[f"U_r{r:02d}"]) == bounds[s][r][1] for r in S.REPETITIONS),
                           "outcome": x["outcome"] == dec["outcome"]}
                    n_cells += len(chk)
                    mism += [[arm, tstr(t), k] for k, v in chk.items() if not v]
                    row["source_upper95_U"] = float(x["upper95_U"])
                    row["matches_source"] = all(chk.values())
                heads.append(row)

    report = {"records": "artifacts/score_records only (no score map, image or checkpoint read)",
              "arms": list(ARMS), "repetitions": list(S.REPETITIONS), "targets": [tstr(t) for t in TARGETS],
              "record_checks_problems": problems, "cells_compared": n_cells, "mismatches": mism,
              "strict_cut_totals": totals, "paired_hit_bounds": heads,
              "all_pass": not problems and not mism, "seconds": round(time.perf_counter() - t0, 1)}
    (a.out / "regeneration_report.json").write_text(json.dumps(report, indent=1, default=float), encoding="utf-8")
    print(json.dumps({"all_pass": report["all_pass"], "cells_compared": n_cells, "mismatches": len(mism),
                      "record_problems": len(problems), "seconds": report["seconds"]}))
    for h in heads:
        if h["target"] == "0.0003":
            print(f"{h['method']:10s} {h['schedule']:9s} upper95_U {h['upper95_U']:+.4f} decision {h['decision_both_schedules']}")
    sys.exit(0 if report["all_pass"] else 1)


if __name__ == "__main__":
    main()
