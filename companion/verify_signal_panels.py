"""Recompute every printed value of Supplementary Table S7, panels (a)-(e), from the staged rows, and check it.

Reads only the companion's artifacts:
  artifacts/tables/signal_normalizer/table_s7_displayed.csv   the printed cells of Table S7 (a)-(e), as text
  artifacts/tables/signal_normalizer/fields.csv               per-field detector normalizers
  artifacts/tables/signal_normalizer/components.csv           per-defect-component score summaries
  artifacts/tables/common_rate/fidelity_signal.csv            per-repetition signal and fidelity rows
  artifacts/tables/common_rate/counts.csv                     per-repetition strict-cut counts

Aggregation (as in the analysis): per repetition, the median over the defect components (score and contrast
quantities) or over the fields (normalizer) of a split; across the ten repetitions, the mean and the two-sided 95%
t-limits of the per-repetition differences from bicubic. The factor is the repetition mean of the median per-field
ratio of the normalizer to the bicubic normalizer of the same field. In the decomposition, the part at the bicubic
normalizer is (rescored arm - bicubic) and the normalizer part is (arm - rescored arm), per repetition; the share is
mean(normalizer part) / mean(total), a point estimate.

Every printed cell must be mapped to exactly one rule, and the recomputed value, rounded to the printed number of
decimals, must equal the printed text. The component and field rows are also tied to the separately staged
per-repetition signal rows: for the six headline arms, the per-repetition medians of the defect score, the clean
99.97th percentile and the ratio recomputed from components.csv must equal the signal rows of fidelity_signal.csv.

Not checked here: the per-field normalizers and per-component scores themselves are derived from reconstructed images
and full score maps, which the release does not distribute; they are not recomputed.

Usage:
    python companion/verify_signal_panels.py --artifacts artifacts --out outputs/signal_panels_check.json
Exit status 0 only if every check passes.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import t as t_dist

REPS = ("7", "11", "13", "17", "19", "23", "29", "31", "37", "41")
REF = "bicubic_reference"
HEADLINE = ("bicubic_reference", "sr_lite", "sr_lite_long", "naf_refit", "naf_refit_long", "true_hr")
ARM = {"Bicubic": REF, "SR-lite (5 epochs)": "sr_lite", "SR-lite (longer fit)": "sr_lite_long",
       "NAF (refit, 20 epochs)": "naf_refit", "NAF (refit, longer fit)": "naf_refit_long",
       "True HR (reference)": "true_hr", "Nearest-neighbour": "nearest", "Bilinear": "bilinear",
       "Lanczos": "lanczos", "Denoised Lanczos": "denoise_lanczos", "Wiener": "wiener", "Sharpened": "sharpened",
       "NAF heuristic": "naf_heuristic"}
SPLIT = {"Nominal": "nominal", "Weak": "weak", "Clean": "clean"}
CHECKS: list[dict] = []


def check(name: str, ok: bool, **detail) -> None:
    CHECKS.append({"check": name, "ok": bool(ok), **detail})


def t95(x) -> tuple[float, float, float]:
    x = np.asarray(x, dtype=float)
    half = float(t_dist.ppf(0.975, x.size - 1) * x.std(ddof=1) / np.sqrt(x.size))
    return float(x.mean()), float(x.mean()) - half, float(x.mean()) + half


def rows(p: Path) -> list[dict]:
    with p.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def fmt(v: float, d: int) -> str:
    s = f"{v:.{d}f}"
    return s[1:] if re.fullmatch(r"-0\.0*", s) else s          # a rounded negative zero prints as zero


def numbers(text: str) -> list[str]:
    return re.findall(r"-?\d+\.\d+|-?\d+", text)


class Rows:
    """Per-repetition medians from the staged field and component rows."""

    def __init__(self, art: Path):
        sn = art / "tables" / "signal_normalizer"
        g = defaultdict(list)
        for r in rows(sn / "fields.csv"):
            g[("normalizer", r["arm"], r["split"], r["repetition"])].append(float(r["normalizer_q98"]))
            if r["arm"] != REF:
                g[("factor", r["arm"], r["split"], r["repetition"])].append(
                    float(r["normalizer_q98"]) / float(r["normalizer_q98_bicubic_same_field"]))
        self.field_pairs = [(r["repetition"], r["arm"], r["split"], r["field"], r["normalizer_q98_bicubic_same_field"])
                            for r in rows(sn / "fields.csv")]
        bic = {(r["repetition"], r["split"], r["field"]): r["normalizer_q98"]
               for r in rows(sn / "fields.csv") if r["arm"] == REF}
        bad = [p for p in self.field_pairs if bic.get((p[0], p[2], p[3])) != p[4]]
        check("fields: bicubic normalizer of the same field equals the bicubic row (all fields)", not bad,
              fields=len(self.field_pairs), mismatches=len(bad))
        for r in rows(sn / "components.csv"):
            for q in ("defect_score_median", "clean_p9997", "ratio", "defect_score_bicubic_normalizer",
                      "raw_contrast"):
                if r[q] not in ("", "nan", "NaN"):
                    g[(q, r["arm"], r["split"], r["repetition"])].append(float(r[q]))
        self.med = {k: float(np.median(v)) for k, v in g.items()}
        self.n = {k: len(v) for k, v in g.items()}

    def reps(self, q: str, arm: str, split: str) -> np.ndarray:
        return np.array([self.med[(q, arm, split, r)] for r in REPS])


class Signal:
    """Per-repetition rows of fidelity_signal.csv."""

    def __init__(self, art: Path):
        self.r = defaultdict(dict)
        for x in rows(art / "tables" / "common_rate" / "fidelity_signal.csv"):
            k = (x["kind"], x["arm_or_pair"], x["split"], x["quantity"])
            self.r[k][x["repetition"]] = x

    def reps(self, kind: str, arm_or_pair: str, split: str, q: str) -> np.ndarray:
        col = "difference" if kind.endswith("_pair") else "value"
        return np.array([float(self.r[(kind, arm_or_pair, split, q)][rep][col]) for rep in REPS])

    def summary(self, kind: str, arm_or_pair: str, split: str, q: str) -> dict:
        return self.r[(kind, arm_or_pair, split, q)]["summary"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--artifacts", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    art = a.artifacts
    R, S = Rows(art), Signal(art)
    counts = defaultdict(dict)
    for x in rows(art / "tables" / "common_rate" / "counts.csv"):
        if x["target"] == "0.0003" and x["cut"] == "strict_fewest":
            counts[x["arm"]][x["repetition"]] = x

    # --- tie the staged component rows to the staged per-repetition signal rows (headline arms)
    for arm in HEADLINE:
        for sp in ("nominal", "weak"):
            for q in ("defect_score_median", "clean_p9997", "ratio"):
                d = float(np.max(np.abs(R.reps(q, arm, sp) - S.reps("signal", arm, sp, q))))
                check(f"components {arm} {sp} {q}: per-repetition medians equal the signal rows", d <= 1e-12,
                      max_abs_diff=d)
    for sp in ("nominal", "weak"):
        d = float(np.max(np.abs(R.reps("raw_contrast", REF, sp) - S.reps("signal", REF, sp, "contrast"))))
        check(f"components bicubic {sp} raw contrast: per-repetition medians equal the signal rows", d <= 1e-12,
              max_abs_diff=d)
    # pair rows are arm minus bicubic per repetition, and their summaries are the t-limits of those rows
    for arm in HEADLINE[1:]:
        for sp in ("nominal", "weak"):
            for q in ("defect_score_median", "clean_p9997", "ratio", "contrast"):
                pr = f"{arm} - {REF}"
                d = float(np.max(np.abs(S.reps("signal_pair", pr, sp, q)
                                        - (S.reps("signal", arm, sp, q) - S.reps("signal", REF, sp, q)))))
                s = S.summary("signal_pair", pr, sp, q)
                m, lo, hi = t95(S.reps("signal_pair", pr, sp, q))
                e = max(abs(m - float(s["difference"])), abs(lo - float(s["lower95"])), abs(hi - float(s["upper95"])))
                check(f"signal_pair {pr} {sp} {q}: rows = arm - bicubic; summary = t-limits", d <= 1e-12 and e <= 1e-12,
                      max_abs_diff_rows=d, max_abs_diff_summary=e)

    def pair(q: str, arm: str, sp: str, src: str) -> np.ndarray:
        if src == "signal":
            return S.reps("signal_pair", f"{arm} - {REF}", sp, q)
        return R.reps(q, arm, sp) - R.reps(q, REF, sp)

    def decomposition(arm: str, sp: str):
        own, sw = R.reps("defect_score_median", arm, sp), R.reps("defect_score_bicubic_normalizer", arm, sp)
        bic = R.reps("defect_score_median", REF, sp)
        return sw - bic, own - sw, own - bic

    def value(c: dict):
        """Recompute one printed cell. Returns (kind, recomputed, rule) with kind 'interval', 'number', 'dash',
        'percent' or 'count'."""
        p, col, arm, sp = c["panel"], c["column"], ARM[c["row_label"]], SPLIT[c["fields"]]
        classical = arm not in HEADLINE
        if p == "a":
            if col == "Raw contrast":
                return "interval", t95(pair("contrast", arm, sp, "signal")), "fidelity_signal signal_pair contrast"
            q = {"Whole": "psnr", "Defect": "defect_region_psnr"}[col]
            return "number", float(np.mean(S.reps("fidelity_pair", f"{arm} - {REF}", sp, q))), \
                f"fidelity_signal fidelity_pair {q} (mean of repetitions)"
        if p == "b":
            q = {"Defect median": "defect_score_median", "Clean 99.97th pct.": "clean_p9997",
                 "Score ratio": "ratio"}[col]
            return "interval", t95(pair(q, arm, sp, "signal")), f"fidelity_signal signal_pair {q}"
        if p == "c":
            if col == "Normalizer":
                return "number", float(np.mean(R.reps("normalizer", arm, sp))), "fields: mean of repetition medians"
            if arm == REF:
                return "dash", None, "bicubic is the reference"
            if col == "Difference from bicubic":
                return "interval", t95(R.reps("normalizer", arm, sp) - R.reps("normalizer", REF, sp)), \
                    "fields: paired repetition medians"
            return "number", float(np.mean(R.reps("factor", arm, sp))), "fields: mean of median per-field ratio"
        if p == "d":
            fixed, norm, total = decomposition(arm, sp)
            if col == "Fixed normalizer":
                return "interval", t95(fixed), "components: rescored - bicubic"
            if col == "Normalizer part":
                return "interval", t95(norm), "components: own - rescored"
            if col == "Part minus fixed":
                return "interval", t95(norm - fixed), "components: normalizer part - fixed part"
            if sp == "nominal":
                return "percent", float(np.mean(norm) / np.mean(total)), "components: mean(norm) / mean(total)"
            return "dash", float(np.mean(norm) / np.mean(total)), "weak share not printed"
        if p == "e":
            if col == "Hits":
                cr = counts[arm]
                h = sum(int(cr[r]["hits_min4"]) for r in REPS)
                n = sum(int(cr[r]["eligible_truths"]) for r in REPS)
                tot = cr["all_10_sum_counts_mean_rates"]
                ok = h == int(tot["hits_min4"]) and n == int(tot["eligible_truths"])
                check(f"counts {arm} 3e-4 strict: per-repetition sums equal the total row", ok, hits=h, truths=n)
                return "count", (h, n), "counts: sum of per-repetition strict-cut hits / eligible truths"
            if col == "Factor":
                if arm == REF:
                    return "number", 1.0, "reference"
                return "number", float(np.mean(R.reps("factor", arm, "nominal"))), \
                    "fields: mean of median per-field ratio"
            if arm == REF:
                return "dash", None, "bicubic is the reference"
            q = {"Defect median": "defect_score_median", "Score ratio": "ratio", "Raw contrast": "contrast"}[col]
            if classical:
                qq = "raw_contrast" if q == "contrast" else q
                return "interval", t95(pair(qq, arm, "nominal", "rows")), f"components: paired {qq}"
            return "interval", t95(pair(q, arm, "nominal", "signal")), f"fidelity_signal signal_pair {q}"
        raise KeyError(c)

    cells = rows(art / "tables" / "signal_normalizer" / "table_s7_displayed.csv")
    out_cells = []
    for c in cells:
        try:
            kind, v, rule = value(c)
        except KeyError as e:
            out_cells.append({**c, "rule": None, "ok": False, "error": f"no rule for this cell ({e})"})
            continue
        shown = c["displayed"]
        nums = numbers(shown)
        if kind == "dash":
            ok, rec = shown == "---", "---"
        elif kind == "count":
            rec = f"{v[0]}/{v[1]}"
            ok = shown == rec
        elif kind == "percent":
            rec = f"{100 * v:.0f}%"
            ok = shown == rec
        elif kind == "number":
            d = len(nums[0].split(".")[1]) if nums and "." in nums[0] else 0
            rec = fmt(v, d)
            ok = len(nums) == 1 and fmt(float(nums[0]), d) == rec
        else:  # interval: "m [lo, hi]"
            d = len(nums[0].split(".")[1]) if nums and "." in nums[0] else 0
            rec = f"{fmt(v[0], d)} [{fmt(v[1], d)}, {fmt(v[2], d)}]"
            ok = len(nums) == 3 and all(fmt(float(n), d) == fmt(x, d) for n, x in zip(nums, v))
        full = None if v is None else (list(v) if isinstance(v, tuple) else v)
        out_cells.append({**c, "rule": rule, "recomputed": rec, "recomputed_full": full, "ok": bool(ok)})
    # every expected cell present: 5 panels with the printed row and column counts
    expected = {"a": 24, "b": 30, "c": 54, "d": 32, "e": 65}
    got = {p: sum(c["panel"] == p for c in cells) for p in "abcde"}
    check("printed cells per panel", got == expected, found=got, expected=expected)
    n_bad = sum(not c["ok"] for c in out_cells)
    check("every printed cell recomputed and equal after rounding", n_bad == 0 and len(out_cells) > 0,
          cells=len(out_cells), mismatches=n_bad)
    rep = {"pass": all(c["ok"] for c in CHECKS) and n_bad == 0, "n_cells": len(out_cells), "n_cells_failed": n_bad,
           "n_checks": len(CHECKS), "n_checks_failed": sum(not c["ok"] for c in CHECKS),
           "checks": CHECKS, "cells": out_cells}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rep, indent=1, default=lambda x: None if isinstance(x, float) and math.isnan(x) else x),
                     encoding="utf-8")
    for c in out_cells:
        if not c["ok"]:
            print(f"MISMATCH ({c['panel']}) {c['row_label']} / {c['fields']} / {c['column']}: printed "
                  f"{c['displayed']!r}, recomputed {c.get('recomputed')!r} {c.get('error', '')}")
    for c in CHECKS:
        if not c["ok"]:
            print("FAILED", c["check"])
    print(json.dumps({k: rep[k] for k in ("pass", "n_cells", "n_cells_failed", "n_checks", "n_checks_failed")}))
    sys.exit(0 if rep["pass"] else 1)


if __name__ == "__main__":
    main()
