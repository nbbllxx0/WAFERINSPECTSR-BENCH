"""Check the plotted values of the retained figures against the staged result tables.

Portable copy of the figure-data check used for the revised figures (final set). It reads only the companion's
artifacts/ folder: the figure data in artifacts/figure_data and the result tables in artifacts/tables. The original
check logic is kept; only the input locations, the phase switch (final set only) and the comparison of figure files
with their build files (the figure PDFs are not part of the companion) differ from the original. Blocks marked
"Companion addition" add checks: every plotted per-policy point of the external-transfer figure against its
per-repetition endpoint and frozen-policy rows; for the fit figure, the mean losses at the milestone epochs and the
selected points against the fit record and the per-repetition table (losses at the other epochs have no independent
record; draw_fit_trajectories.py redraws that figure); the pitch figure's descriptive-panel means and interval ends
against the levels table and its effect-panel sign counts; and further plotted or recorded columns (marker-fill
flags, bounds, outcomes, SDs, mean-line ends) against their source rows.
The image crops of the before/after figure and the galleries are checked by check_illustrations.py and redrawn by
draw_plates.py; here only their printed values and labels are compared with the illustration manifest.

Usage:
    python companion/verify_figure_data.py --artifacts artifacts --out outputs/figure_data_check.json
Exit status 0 only if every check passes.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as t_dist

import argparse

_ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
_ap.add_argument("--artifacts", type=Path, default=Path(__file__).resolve().parents[1] / "artifacts")
_ap.add_argument("--out", type=Path, required=True)
_args = _ap.parse_args()
ART = _args.artifacts
TB = ART / "tables"
DATA_DIR = ART / "figure_data"
PHASE = "final"

FD = DATA_DIR
REPS10 = ["7", "11", "13", "17", "19", "23", "29", "31", "37", "41"]
checks: list[dict] = []
NOTES: dict = {}   # descriptive counts written beside the checks; not pass/fail

RATE_FINAL = TB / "common_rate"
RATE = RATE_FINAL
PITCH = TB / "pitch"
SEM = TB / "external"
MAN_CORE = TB / "illustrations" / "illustration_manifest_core.json"
MAN_FINAL = TB / "illustrations" / "illustration_manifest.json"


def chk(name, plotted, source, tol=1e-9):
    """A plotted number against its source number."""
    ok = bool(np.isclose(float(plotted), float(source), rtol=0, atol=tol))
    checks.append(dict(check=name, kind="value", plotted=float(plotted), source=float(source), ok=ok))


def flag(name, plotted, source, ok, kind="label"):
    """A non-numeric comparison: a label, cut name, category or row set (kind 'label'), or a final file against its
    phase file (kind 'file_equality')."""
    checks.append(dict(check=name, kind=kind, plotted=str(plotted), source=str(source), ok=bool(ok)))


def read(p):
    return pd.read_csv(p, low_memory=False)


def maps_tables():
    rep = read(TB / "frozen_policy" / "frozen_policy_by_repetition.csv")
    agg = json.load(open(TB / "frozen_policy" / "frozen_policy_aggregate.json"))
    if PHASE != "archive":
        rep = pd.concat([rep, read(TB / "frozen_policy" / "frozen_policy_by_repetition_fit.csv")])
        agg.update(json.load(open(TB / "frozen_policy" / "frozen_policy_aggregate_fit.json")))
    return rep, agg


# ------------------------------------------------------------------------------------------------ core data figures

def t95(x):
    """Mean and 95% t-interval, as jmbase.scoring.t_interval."""
    x = np.asarray(x, dtype=float)
    half = float(t_dist.ppf(0.975, x.size - 1) * x.std(ddof=1) / np.sqrt(x.size))
    return float(x.mean()), float(x.mean()) - half, float(x.mean()) + half


def recount_bounds(loc, arm, target, endpoint):
    """Per-repetition paired bounds recomputed from this phase's localization.csv (residual detector, min area 4).

    Localised hits (hit_admissible_set_min4): L = min hits(learned) - max hits(bicubic), U = max hits(learned) -
    min hits(bicubic), minimum and maximum over the whole admissible +-10% window of each arm. Touches
    (touch_plateau_ends): L = learned strict fewest end - bicubic liberal most end; U = learned liberal most end -
    bicubic strict fewest end. Also returns the bracket-end shortcut for hits, to count where it differs."""
    def rows(a):
        d = loc[(loc.arm == a) & (loc.detector == "residual") & (loc.min_area == 4) & np.isclose(loc.target, target)]
        return d.set_index(d.repetition.astype(str)).loc[REPS10]
    le, bi = rows(arm), rows("bicubic_reference")
    if endpoint == "localised_hits":
        L = (le.hits_min - bi.hits_max).to_numpy(float)
        U = (le.hits_max - bi.hits_min).to_numpy(float)
        Ls = (le.hits_at_strict_fewest - bi.hits_at_liberal_most).to_numpy(float)
        Us = (le.hits_at_liberal_most - bi.hits_at_strict_fewest).to_numpy(float)
        return L, U, int(np.sum((Ls != L) | (Us != U)))
    L = (le.touches_at_strict_fewest - bi.touches_at_liberal_most).to_numpy(float)
    U = (le.touches_at_liberal_most - bi.touches_at_strict_fewest).to_numpy(float)
    return L, U, 0


def s_common_rate():
    cr = read(FD / "fig_common_rate.csv")
    cn, pb, fr = read(RATE / "counts.csv"), read(RATE / "paired_bounds.csv"), read(RATE / "alarms_froc.csv")
    loc = read(RATE / "localization.csv")
    # The two-schedule decision rows exist only after the fit arms; the archive phase never reads the final table.
    pb_final = read(RATE_FINAL / "paired_bounds.csv") if PHASE != "archive" else None
    tot = cn[(cn.repetition == "all_10_sum_counts_mean_rates") & (cn.cut == "strict_fewest") & (cn.detector == "residual")]
    for _, r in cr[cr.panel.isin(["a", "b"])].iterrows():
        col = "hits_min4" if r.endpoint == "localised_hits" else "touches"
        flag(f"common_rate {r.arm} {r.target} {r.endpoint} totals cut", r.totals_cut, "strict_fewest",
             r.totals_cut == "strict_fewest")
        chk(f"common_rate {r.arm} {r.target} {r.endpoint} learned total (strict_fewest)", r.learned_total,
            tot[(tot.arm == r.arm) & (tot.target == r.target)][col].iloc[0])
        chk(f"common_rate bicubic {r.target} {r.endpoint} total (strict_fewest)", r.bicubic_total,
            tot[(tot.arm == "bicubic_reference") & (tot.target == r.target)][col].iloc[0])
        ep = "hit_admissible_set_min4" if r.endpoint == "localised_hits" else "touch_plateau_ends"
        own = pb[(pb.status == "confirmatory") & (pb.learned_arm == r.arm) & (pb.target == r.target) & (pb.endpoint == ep)]
        for c in ("lower95_L", "mean_L", "mean_U", "upper95_U"):
            chk(f"common_rate {r.arm} {r.target} {r.endpoint} {c} vs this phase's confirmatory row", r[c], own[c].iloc[0])
        chk(f"common_rate {r.arm} {r.target} {r.endpoint} reps_U_lt_0 vs this phase's confirmatory row",
            r.reps_U_lt_0, own.reps_U_lt_0.iloc[0], 0)
        chk(f"common_rate {r.arm} {r.target} {r.endpoint} reps_outside_tolerance vs this phase's confirmatory row",
            r.reps_outside_tolerance, own.reps_outside_tolerance.iloc[0], 0)
        flag(f"common_rate {r.arm} {r.target} {r.endpoint} outcome vs this phase's confirmatory row", r.outcome,
             own.outcome.iloc[0], r.outcome == own.outcome.iloc[0])
        # independent recount of the plotted bounds from this phase's per-repetition ranges and cuts
        Lr, Ur, n_short = recount_bounds(loc, r.arm, r.target, r.endpoint)
        mL, lL, _ = t95(Lr)
        mU, _, uU = t95(Ur)
        for c, v in (("mean_L", mL), ("lower95_L", lL), ("mean_U", mU), ("upper95_U", uU)):
            chk(f"common_rate {r.arm} {r.target} {r.endpoint} {c} recounted from localization.csv", r[c], v, 1e-9)
        if r.endpoint == "localised_hits":
            NOTES.setdefault("hit_bounds_differing_from_bracket_end_shortcut", {})[f"{r.arm} {r.target:g}"] = n_short
        if PHASE == "archive":
            continue
        # independent row of the final table: the two-schedule decision row carries each schedule's U
        sch = "longer" if r.arm.endswith("_long") else "submitted"
        two = pb_final[(pb_final.status == "confirmatory_two_schedule_decision") & (pb_final.method == r.arm.replace("_long", ""))
                       & (pb_final.target == r.target) & (pb_final.endpoint == ep)].iloc[0]
        chk(f"common_rate {r.arm} {r.target} {r.endpoint} upper95_U vs final two-schedule row", r.upper95_U,
            two[f"upper95_U_{sch}"])
        chk(f"common_rate {r.arm} {r.target} {r.endpoint} mean_U vs final two-schedule row", r.mean_U, two[f"mean_U_{sch}"])
    for _, r in cr[cr.panel == "c/d"].iterrows():
        reps = fr[(fr.arm == r.arm) & (fr.detector == "residual") & (fr.curve_target == r.target)
                  & fr.repetition.astype(str).isin(REPS10)]
        chk(f"froc {r.arm} {r.target} composite FA mean of reps", r.fa_per_field_composite_min4,
            reps.fa_per_field_composite_min4.mean())
        chk(f"froc {r.arm} {r.target} touches mean of reps", r.touches_mean, reps.touches.mean())
        chk(f"froc {r.arm} {r.target} hits mean of reps", r.hits_min4_mean, reps.hits_min4.mean())
        chk(f"froc {r.arm} {r.target} eligible truths per repetition", r.eligible, reps.eligible_truths.mean(), 0)
        # Companion addition: the marker fill (open = some repetition without an attainable cut in tolerance)
        n_out = int(reps.outside_tolerance.astype(str).eq("True").sum())
        mrow = fr[(fr.arm == r.arm) & (fr.detector == "residual") & (fr.curve_target == r.target)
                  & (fr.repetition.astype(str) == "mean_of_10")]
        flag(f"froc {r.arm} {r.target} outside_tolerance (marker fill) recounted", f"{n_out}_of_10",
             r.outside_tolerance, f"{n_out}_of_10" == r.outside_tolerance == mrow.outside_tolerance.iloc[0])
        flag(f"froc {r.arm} {r.target} point cut", r.point_cut, "strict_level_fewest_end",
             r.point_cut == "strict_level_fewest_end")
    # The curve points are the strict-level fewest ends: at the two main targets they equal the strict_fewest counts.
    for arm in cr[cr.panel == "c/d"].arm.unique():
        for t in (3e-4, 1e-4):
            for rep in REPS10:
                f = fr[(fr.arm == arm) & (fr.detector == "residual") & (fr.curve_target == t) & (fr.repetition.astype(str) == rep)]
                c = cn[(cn.arm == arm) & (cn.detector == "residual") & (cn.target == t) & (cn.cut == "strict_fewest")
                       & (cn.repetition.astype(str) == rep)]
                chk(f"froc {arm} {t} rep-row touches equal strict_fewest count", f.touches.iloc[0], c.touches.iloc[0], 0)
                chk(f"froc {arm} {t} rep-row hits equal strict_fewest count", f.hits_min4.iloc[0], c.hits_min4.iloc[0], 0)


def s_fidelity():
    fd = read(FD / "fig_fidelity_detection.csv")
    cn, fsig = read(RATE / "counts.csv"), read(RATE / "fidelity_signal.csv")
    _, agg = maps_tables()
    tot = cn[(cn.repetition == "all_10_sum_counts_mean_rates") & (cn.cut == "strict_fewest") & (cn.detector == "residual")]
    for _, r in fd.iterrows():
        flag(f"fidelity {r.arm} counts cut", f"{r.counts_cut} {r.counts_target}", "strict_fewest 0.0003",
             r.counts_cut == "strict_fewest" and r.counts_target == 3e-4)
        chk(f"fidelity {r.arm} windowed SSIM mean vs frozen-policy aggregate", r.ssim_mean, agg[r.arm]["test_windowed_ssim"]["mean"])
        t = tot[(tot.arm == r.arm) & (tot.target == 3e-4)].iloc[0]
        chk(f"fidelity {r.arm} hits total vs all-10 row", r.hits_total, t.hits_min4, 0)
        chk(f"fidelity {r.arm} touches total vs all-10 row", r.touches_total, t.touches, 0)
        chk(f"fidelity {r.arm} hits mean x 10 = total", r.hits_mean * 10, r.hits_total)
        chk(f"fidelity {r.arm} touches mean x 10 = total", r.touch_mean * 10, r.touches_total)
        chk(f"fidelity {r.arm} eligible truths", r.eligible_total, t.eligible_truths, 0)
        s = fsig[(fsig.kind == "fidelity") & (fsig.split == "nominal") & (fsig.quantity == "windowed_ssim")
                 & (fsig.arm_or_pair == r.arm) & fsig.repetition.astype(str).isin(REPS10)]["value"].astype(float)
        c = cn[(cn.arm == r.arm) & (cn.detector == "residual") & (cn.cut == "strict_fewest") & (cn.target == 3e-4)
               & cn.repetition.astype(str).isin(REPS10)]
        chk(f"fidelity {r.arm} SSIM range uses 10 repetitions", len(s), 10, 0)
        chk(f"fidelity {r.arm} SSIM min", r.ssim_min, s.min(), 1e-12)
        chk(f"fidelity {r.arm} SSIM max", r.ssim_max, s.max(), 1e-12)
        chk(f"fidelity {r.arm} hits min", r.hits_min, c.hits_min4.min(), 0)
        chk(f"fidelity {r.arm} hits max", r.hits_max, c.hits_min4.max(), 0)
        chk(f"fidelity {r.arm} touches min", r.touch_min, c.touches.min(), 0)
        chk(f"fidelity {r.arm} touches max", r.touch_max, c.touches.max(), 0)
        # Companion addition: the recorded sample SDs (the drawn bars span minimum to maximum)
        chk(f"fidelity {r.arm} SSIM SD", r.ssim_sd, s.std(ddof=1), 1e-12)
        chk(f"fidelity {r.arm} hits SD", r.hits_sd, c.hits_min4.astype(float).std(ddof=1), 1e-12)
        chk(f"fidelity {r.arm} touches SD", r.touch_sd, c.touches.astype(float).std(ddof=1), 1e-12)


def s_transfer():
    ft = read(FD / "fig_frozen_transfer.csv")
    rep, agg = maps_tables()
    for _, r in ft.iterrows():
        a = agg[r.arm]
        chk(f"transfer {r.arm} selection feasible", r.selection_feasible, a["selection_feasible"], 0)
        chk(f"transfer {r.arm} held-out feasible", r.test_feasible, a["test_feasible"], 0)
        chk(f"transfer {r.arm} mean held-out FPR", r.mean_test_fpr, a["test_fpr"]["mean"], 1e-12)
        chk(f"transfer {r.arm} mean recall", r.mean_test_recall, a["test_recall"]["mean"], 1e-12)
        src = rep[rep.arm == r.arm]
        chk(f"transfer {r.arm} zero calibration FPRs", r.n_zero_calibration_fpr,
            int((src.policy_clean_calibration_fpr == 0).sum()), 0)
        chk(f"transfer {r.arm} zero held-out FPRs", r.n_zero_test_fpr, int((src.test_fpr == 0).sum()), 0)
        # Companion addition: the mean line's calibration end and the recall spread, from the per-repetition rows
        chk(f"transfer {r.arm} repetitions", len(src), 10, 0)
        chk(f"transfer {r.arm} mean calibration FPR", r.mean_clean_calibration_fpr,
            src.policy_clean_calibration_fpr.mean(), 1e-15)
        chk(f"transfer {r.arm} mean held-out FPR from repetitions", r.mean_test_fpr, src.test_fpr.mean(), 1e-15)
        chk(f"transfer {r.arm} mean recall from repetitions", r.mean_test_recall, src.test_recall.mean(), 1e-15)
        chk(f"transfer {r.arm} recall population SD", r.sd_test_recall, src.test_recall.std(ddof=0), 1e-15)
        chk(f"transfer {r.arm} selection feasible from repetitions", r.selection_feasible,
            int(src.selection_feasible.astype(str).eq("True").sum()), 0)
        chk(f"transfer {r.arm} held-out feasible from repetitions", r.test_feasible,
            int(src.test_feasible.astype(str).eq("True").sum()), 0)


def s_pitch():
    pc = read(FD / "fig_pitch_control.csv")
    eff = json.load(open(PITCH / "contrasts_summary.json"))["effects"]
    for _, r in pc[pc.panel.isin(["c", "d"])].iterrows():
        e = eff[f"{r.method}|{r.set}|{r.endpoint}|{r.effect}"]
        for c in ("mean", "ci95_lo", "ci95_hi"):
            chk(f"pitch {r.method}|{r.set}|{r.endpoint}|{r.effect} {c}", r[c], e[c], 1e-12)
    # Companion addition: the effect panels' repetition counts against the contrast table, and every plotted mean
    # and interval end of the two descriptive panels against the descriptive levels table.
    ct = read(PITCH / "contrasts_T5.csv").set_index(["method", "set", "endpoint", "effect"])
    for _, r in pc[pc.panel.isin(["c", "d"])].iterrows():
        s = ct.loc[(r.method, r.set, r.endpoint, r.effect)]
        chk(f"pitch {r.method}|{r.set}|{r.endpoint}|{r.effect} repetitions positive", r.positive, s.n_positive, 0)
        chk(f"pitch {r.method}|{r.set}|{r.endpoint}|{r.effect} repetitions negative", r.negative, s.n_negative, 0)
    lvt = read(PITCH / "descriptive_levels_T5.csv")
    cols = {"mean_fpr": ("mean_fpr", "fpr_ci95_lo", "fpr_ci95_hi"),
            "mean_false_alarms_min4": ("mean_false_alarms_min4", "a4_ci95_lo", "a4_ci95_hi")}
    ab = pc[pc.panel.isin(["a", "b"])]
    flag("pitch descriptive panels: 8 plotted levels", len(ab), 8, len(ab) == 8)
    for _, r in ab.iterrows():
        s = lvt[(lvt.method == r.method) & (lvt.set == r.set) & (lvt.pitch_arm == r.pitch_arm)
                & (lvt.present == int(r.present))]
        tag = f"pitch level {r.method}|{r.set}|{r.pitch_arm}|present={int(r.present)} {r.quantity}"
        flag(f"{tag}: one levels-table row", len(s), 1, len(s) == 1)
        if len(s) != 1:
            continue
        s = s.iloc[0]
        for plotted, src in zip(("mean", "ci95_lo", "ci95_hi"), cols[r.quantity]):
            chk(f"{tag} {plotted}", r[plotted], s[src], 1e-15)
    lv, lf = pc[pc.panel == "a"], pc[pc.panel == "b"]
    # values quoted in the text: defect-free FPR 3.7e-4 (calibration pitch) and 15.5e-4 (test pitch); false alarms 2.4 and 8.7
    chk("pitch level joint absent cal FPR (rounded 3.7e-4)", round(lv[(lv.present == 0) & (lv.pitch_arm == "cal")]["mean"].iloc[0] * 1e4, 1), 3.7, 0)
    chk("pitch level joint absent test FPR (rounded 15.5e-4)", round(lv[(lv.present == 0) & (lv.pitch_arm == "test")]["mean"].iloc[0] * 1e4, 1), 15.5, 0)
    chk("pitch level joint absent cal FA (rounded 2.4)", round(lf[(lf.present == 0) & (lf.pitch_arm == "cal")]["mean"].iloc[0], 1), 2.4, 0)
    chk("pitch level joint absent test FA (rounded 8.7)", round(lf[(lf.present == 0) & (lf.pitch_arm == "test")]["mean"].iloc[0], 1), 8.7, 0)


def s_external():
    ex = read(FD / "fig_external_transfer.csv")
    ap = read(SEM / "aggregate_primary.csv")
    ext = read(SEM / "figure_data_external.csv")
    rep, _ = maps_tables()
    for _, r in ex.iterrows():
        a = ap[(ap.population == "primary") & (ap.is_primary_path == 1) & (ap.arm == r.arm)].iloc[0]
        chk(f"external {r.arm} FPR mean", r.mean_external_fpr, a.clean_region_fpr_mean, 1e-12)
        chk(f"external {r.arm} recall mean", r.mean_external_recall, a.image_macro_recall_mean, 1e-12)
        chk(f"external {r.arm} feasible", r.external_feasible, a.feasible_count, 0)
        chk(f"external {r.arm} aggregate feasible", r.aggregate_feasible, a.feasible_count, 0)
        flag(f"external {r.arm} score path = primary path", r.path, a.path, r.path == a.path)
        # Companion addition: the mean line's synthetic end, from the frozen-policy held-out FPRs of the same arm
        chk(f"external {r.arm} mean synthetic FPR = mean frozen-policy held-out FPR", r.mean_synthetic_test_fpr,
            rep[rep.arm == r.arm].test_fpr.mean(), 1e-15)
        x = np.sort(ext[ext.arm == r.arm].synthetic_nominal_test_fpr.to_numpy())
        y = np.sort(rep[rep.arm == r.arm].test_fpr.to_numpy())
        chk(f"external {r.arm} synthetic FPRs equal the frozen-policy held-out FPRs (max abs diff)",
            float(np.max(np.abs(x - y))) if len(x) == len(y) == 10 else 1.0, 0.0, 1e-15)
    # Companion addition: every plotted per-policy point, against the per-repetition endpoint and policy rows.
    per = read(SEM / "per_rep_endpoints.csv")
    per = per[(per.population == "primary") & (per.is_primary_path == 1)]
    reps_sorted = sorted(int(v) for v in REPS10)
    pairs = (("external_clean_region_fpr", "clean_region_fpr"), ("external_image_macro_recall", "image_macro_recall"),
             ("external_verified_clean_crop_call_fraction", "verified_clean_crop_call_fraction"),
             ("external_false_alarms_per_verified_clean_field_min4", "false_alarms_per_verified_clean_field_min4"),
             ("external_windowed_ssim", "windowed_ssim"))
    for arm in ex.arm:
        pts = ext[ext.arm == arm]
        flag(f"external {arm} per-policy points: ten repetitions", sorted(pts.repetition_index.astype(int)),
             list(range(1, 11)), sorted(pts.repetition_index.astype(int)) == list(range(1, 11)))
        for _, pt in pts.iterrows():
            repn = reps_sorted[int(pt.repetition_index) - 1]
            src = per[(per.arm == arm) & (per.repetition.astype(int) == repn)]
            if len(src) != 1:
                flag(f"external {arm} rep {repn} endpoint row", len(src), 1, False)
                continue
            src = src.iloc[0]
            flag(f"external {arm} rep {repn} path", pt.path, src.path, str(pt.path) == str(src.path))
            for col_fig, col_src in pairs:
                if col_src == "windowed_ssim" and arm == "deeplabv3":   # direct detector: no reconstruction
                    flag(f"external {arm} rep {repn} windowed_ssim empty in both (no reconstruction)",
                         pt[col_fig], src[col_src], bool(pd.isna(pt[col_fig]) and pd.isna(src[col_src])))
                    continue
                chk(f"external {arm} rep {repn} {col_src}", pt[col_fig], src[col_src], 0)
            pol = rep[(rep.arm == arm) & (rep.repetition.astype(int) == repn)]
            chk(f"external {arm} rep {repn} synthetic held-out FPR", pt.synthetic_nominal_test_fpr,
                pol.test_fpr.iloc[0] if len(pol) == 1 else np.nan, 0)
        a = ap[(ap.population == "primary") & (ap.is_primary_path == 1) & (ap.arm == arm)].iloc[0]
        chk(f"external {arm} feasible policies recounted from the points (FPR <= 4.5e-4)",
            int((pts.external_clean_region_fpr <= 4.5e-4).sum()), a.feasible_count, 0)


def s_fit():
    ftj = read(FD / "fig_fit_trajectories.csv")
    s2 = json.load(open(TB / "fit" / "results.json"))["S2_selected_milestones"]
    for model, key in (("srlite", "srlite"), ("naf_refit", "naf")):
        sel = ftj[(ftj.model == model) & ftj.selected_epoch.notna()].selected_epoch.astype(int)
        for ep, n in s2[key]["counts"].items():
            chk(f"fit {model} repetitions selecting epoch {ep}", int((sel == int(ep)).sum()), n, 0)
    # Companion addition: the plotted validation losses (trajectories, their per-epoch mean and the selected points)
    # against the fit record and the per-repetition table.
    tr = read(TB / "fit" / "trajectories.csv")
    res = json.load(open(TB / "fit" / "results.json"))
    prep = read(TB / "fit" / "per_repetition.csv").set_index("repetition")
    s3 = res["S3_trajectory_summary"]
    for model, key, col in (("srlite", "srlite", "srlite_long"), ("naf_refit", "naf", "naf_long")):
        d = tr[tr.model == model]
        flag(f"fit {model} trajectories: ten repetitions, finite losses", int(d.repetition.nunique()), 10,
             d.repetition.nunique() == 10 and bool(np.isfinite(d.val_l1).all()))
        m = d.groupby("epochs_completed").val_l1.mean()
        for ep, v in s3[f"{key}_mean_val_l1_by_milestone"].items():
            chk(f"fit {model} mean validation L1 at epoch {ep} (plotted mean line) vs fit record", m[int(ep)], v, 1e-15)
            fig_v = ftj[(ftj.model == model) & (ftj.milestone_epoch == int(ep))].mean_val_l1
            chk(f"fit {model} figure-data mean at epoch {ep}", fig_v.iloc[0] if len(fig_v) == 1 else np.nan, v, 1e-15)
        sel_rows = d[d.selected == 1]
        flag(f"fit {model} one selected point per repetition", len(sel_rows), 10,
             len(sel_rows) == 10 and sel_rows.repetition.nunique() == 10)
        for _, r in sel_rows.iterrows():
            rp = int(r.repetition)
            chk(f"fit {model} rep {rp} selected epoch vs per-repetition table", r.epochs_completed,
                prep.loc[rp, f"{col}_selected_milestone"], 0)
            chk(f"fit {model} rep {rp} selected validation L1 vs per-repetition table", r.val_l1,
                prep.loc[rp, f"{col}_selected_val_l1"], 1e-15)
        fig_sel = np.sort(ftj[(ftj.model == model) & ftj.selected_epoch.notna()].val_l1.to_numpy())
        chk(f"fit {model} figure-data selected points equal the trajectory rows (max abs diff)",
            float(np.max(np.abs(fig_sel - np.sort(sel_rows.val_l1.to_numpy())))) if fig_sel.size == 10 else 1.0, 0, 1e-15)
    for _, r in tr[(tr.model == "srlite") & (tr.epochs_completed == 5)].iterrows():
        chk(f"fit srlite rep {int(r.repetition)} epoch-5 validation L1 vs per-repetition table", r.val_l1,
            prep.loc[int(r.repetition), "srlite_long_ep5_val_l1"], 1e-15)


def s_plate():
    ba = read(FD / "fig_before_after.csv")
    rc = ba[ba.panel == "b"].set_index("arm").raw_contrast
    for arm, v, nd in (("bicubic", 0.04630, 5), ("sr_lite_rule", 0.04621, 5), ("sr_lite_submitted", 0.0435, 4),
                       ("true_hr", 0.164, 3)):
        chk(f"plate raw contrast {arm} (text rounding)", round(rc[arm], nd), v, 0)
    sc = ba[ba.panel == "c"].set_index("arm").defect_score_median
    for arm, v in (("bicubic", 0.782), ("sr_lite_rule", 0.394), ("sr_lite_submitted", 0.430), ("true_hr", 0.776)):
        chk(f"plate defect median score {arm}", round(sc[arm], 3), v, 0)
    man = json.load(open(MAN_CORE, encoding="utf-8"))
    chk("plate candidate pool (main case) vs manifest n", ba[ba.panel == "all"].candidates.iloc[0],
        {c["category"]: c for c in man["cases"]}["main_before_after"]["n"], 0)


def s_gallery(manifest, files, expect_categories):
    man = json.load(open(manifest, encoding="utf-8"))
    mc = {c["category"]: c for c in man["cases"]}
    gal = []
    for fname in files:
        gdf = read(FD / fname)
        gal.append(gdf)
        for _, r in gdf.iterrows():
            c = mc[r.category]
            key = [k for k in c["settings"] if k.split("|")[0].endswith(":" + r.arm) and k.endswith("|" + r.setting)]
            if len(key) != 1:
                flag(f"gallery {r.category} {r.arm} setting key", r.setting, key, False)
                continue
            st = c["settings"][key[0]]
            chk(f"gallery {r.category} {r.arm} touch", r.touch, st["touch"], 0)
            chk(f"gallery {r.category} {r.arm} hit", r.hit, st["hit"], 0)
            chk(f"gallery {r.category} {r.arm} attained rate", r.attained_rate, st["attained_rate"], 1e-15)
            if r.setting == "frozen_policy":
                chk(f"gallery {r.category} {r.arm} frozen feasibility", bool(r.feasible),
                    bool(st["frozen_policy_feasible_heldout"]), 0)
            if "bicubic_call_overlay" in gdf.columns and r.arm != "bicubic_reference":
                # The bicubic score panel shows a call only where the manifest names a bicubic setting.
                named_bic = any("bicubic" in k for k in c["named_settings"])
                flag(f"gallery {r.category} bicubic call overlay", r.bicubic_call_overlay,
                     "drawn" if named_bic else "omitted", r.bicubic_call_overlay == ("drawn" if named_bic else "omitted"))
    drawn = set(pd.concat(gal).category)
    flag(f"gallery figures draw the expected categories once ({manifest.name})", sorted(drawn),
         sorted(expect_categories(man)), drawn == set(expect_categories(man))
         and len(pd.concat(gal).drop_duplicates(["category"])) == len(drawn))
    flag("gallery empty categories", man["category_counts"]["empty"], ["detected_control_shared"],
         man["category_counts"]["empty"] == ["detected_control_shared"])


def populated(man):
    return {c["category"] for c in man["cases"] if c.get("npz_prefix")} - {"main_before_after"}


def misses_omit_bicubic_call():
    """Every misses-gallery row has no named bicubic setting, so its bicubic call overlay is omitted."""
    g = read(FD / "fig_gallery_reconstruction_misses.csv")
    flag("misses gallery: bicubic call overlay omitted on every row", sorted(set(g.bicubic_call_overlay)), ["omitted"],
         set(g.bicubic_call_overlay) == {"omitted"})


# ------------------------------------------------------------------------------------------------ second detector

def s_detector():
    dc = read(FD / "fig_detector_comparison.csv")
    pb = read(RATE_FINAL / "paired_bounds.csv")
    pb2 = read(TB / "second_detector" / "det2_paired_bounds.csv")
    cn, cn2 = read(RATE_FINAL / "counts.csv"), read(TB / "second_detector" / "det2_counts.csv")
    for _, r in dc[dc.panel == "a"].iterrows():
        sch = "longer" if r.arm.endswith("_long") else "submitted"
        src = pb2 if r.detector == "second" else pb
        two = src[(src.status == "confirmatory_two_schedule_decision") & (src.method == r.arm.replace("_long", ""))
                  & (src.target == r.target) & (src.endpoint == "hit_admissible_set_min4")].iloc[0]
        chk(f"{r.detector} {r.arm} {r.target} upper95_U", r.upper95_U, two[f"upper95_U_{sch}"])
        chk(f"{r.detector} {r.arm} {r.target} mean_U", r.mean_U, two[f"mean_U_{sch}"])
        chk(f"{r.detector} {r.arm} {r.target} lower95_L", r.lower95_L, two[f"lower95_L_{sch}"])
        chk(f"{r.detector} {r.arm} {r.target} mean_L", r.mean_L, two[f"mean_L_{sch}"])
        chk(f"{r.detector} {r.arm} {r.target} reps outside tolerance (this schedule)", r.reps_outside_tolerance,
            two[f"reps_outside_tolerance_{sch}"], 0)
        flag(f"{r.detector} {r.arm} {r.target} outcome = two-schedule decision", r.outcome, two.outcome,
             r.outcome == two.outcome)
        if r.detector == "second":
            chk(f"det2 {r.arm} {r.target} reps outside tolerance", r.reps_outside_tolerance,
                two[f"reps_outside_tolerance_{sch}"], 0)
            flag(f"det2 {r.arm} {r.target} outcome label", r.outcome, two.outcome,
                 str(two.outcome) == "unresolved_rate_not_comparable")
    for panel, cnx, det in (("b", cn, "residual"), ("c", cn2, "second_detector_hr_unet")):
        for arm, g in dc[dc.panel == panel].groupby("arm"):
            src = cnx[(cnx.arm == arm) & (cnx.detector == det) & (cnx.target == 3e-4) & cnx.repetition.isin(REPS10)]
            s = src[src.cut == "strict_fewest"].set_index("repetition").attained_nominal_rate
            lib = src[src.cut == "liberal_most"].set_index("repetition").attained_nominal_rate
            reps_sorted = sorted(s.index, key=int)
            for _, rr in g.iterrows():
                rep = reps_sorted[int(rr.repetition_index) - 1]
                chk(f"det panel {panel} {arm} rep{int(rr.repetition_index)} strict end", rr.strict_rate, s[rep], 1e-12)
                chk(f"det panel {panel} {arm} rep{int(rr.repetition_index)} permissive end", rr.liberal_rate, lib[rep], 1e-12)
                ot = src[src.cut == "strict_fewest"].set_index("repetition").outside_tolerance.astype(str)[rep]
                flag(f"det panel {panel} {arm} rep{int(rr.repetition_index)} outside tolerance", rr.outside_tolerance, ot,
                     str(rr.outside_tolerance) == ot)


# ------------------------------------------------------------------------------------------------ run (final set)

def s_identifiers():
    """Companion addition: the figure and panel identifiers select the rows checked above, so a changed identifier
    would skip rows silently. Every row must carry its file's figure name, and each panel its expected row count."""
    panels = {"fig_common_rate": {"a": 8, "b": 8, "c/d": 54}, "fig_detector_comparison": {"a": 16, "b": 60, "c": 60},
              "fig_pitch_control": {"a": 4, "b": 4, "c": 24, "d": 24}}
    for name in ("fig_common_rate", "fig_detector_comparison", "fig_external_transfer", "fig_fit_trajectories",
                 "fig_frozen_transfer", "fig_pitch_control"):
        d = read(FD / f"{name}.csv")
        flag(f"{name}: every row carries the figure name", sorted(d.figure.astype(str).unique()), [name],
             list(d.figure.astype(str).unique()) == [name])
        if name in panels:
            got = {str(k): int(v) for k, v in d.panel.astype(str).value_counts().items()}
            flag(f"{name}: rows per panel", got, panels[name], got == panels[name])


s_common_rate(); s_fidelity(); s_transfer(); s_pitch(); s_external(); s_fit(); s_plate(); s_identifiers()
s_gallery(MAN_FINAL, ["fig_gallery_reconstruction_misses.csv", "fig_gallery_reconstruction_controls.csv",
                      "fig_gallery_detectors.csv"], populated)
misses_omit_bicubic_call()
s_detector()

bad = [c for c in checks if not c["ok"]]
n_by_kind = {k: sum(c["kind"] == k for c in checks) for k in ("value", "label")}
_args.out.parent.mkdir(parents=True, exist_ok=True)
_args.out.write_text(json.dumps({"n_checks": len(checks), "n_checks_by_kind": n_by_kind, "n_failed": len(bad),
                                 "failed": bad, "notes": NOTES, "checks": checks}, indent=1, default=str),
                     encoding="utf-8")
print(f"figure data: {len(checks)} checks ({n_by_kind}), {len(bad)} failed")
sys.exit(1 if bad else 0)
